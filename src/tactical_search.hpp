#pragma once
#include "search.hpp"
#include <array>
#include <cmath>
#include <limits>

namespace sg {

// Selective PVS, not MCTS. Policy guides work allocation; forcing moves
// bypass the quiet budget. The classic implementation is retained for A/B.
struct TacticalSearch {
    const Net& net; Limits lim;
    std::vector<Entry> tt=std::vector<Entry>(1<<16);
    std::array<std::array<int,P+1>,2> history{};
    std::array<std::array<int,2>,64> killers{};
    uint64_t nodes=0,qnodes=0,cutoffs=0,reductions=0,researches=0,extensions=0;
    int rootBest=PASS,rootPartial=PASS;bool partial=false;
    std::chrono::steady_clock::time_point deadline;
    struct Stop{};
    struct Move {int p;float rank,prior;int capture,save,pressure;bool forcing,eye;};
    TacticalSearch(const Net& n,Limits l):net(n),lim(l){
        for(auto& k:killers)k={-1,-1};
    }
    void check() const{
        if(nodes>=lim.nodes||std::chrono::steady_clock::now()>=deadline)throw Stop{};
    }
    int terminal(const Board& b) const {
        const double d=b.areaScore()*(b.turn==BLACK?1:-1);
        if(std::abs(d)<1e-8)return 0;
        return (d>0?1:-1)*(20000+int(std::min(1000.0,std::abs(d)*2)));
    }
    int evaluate(const Board& b,const Acc& a) const{return net.eval(b,a);}
    Move classify(const Board& b,int p,float prior) const {
        int cap=0,save=0,pressure=0,friendN=0,adj=0;
        std::array<uint16_t,4> seen{};int used=0;
        b.neighbors(p,[&](int q){
            ++adj; if(!b.stones[q])return;
            if(b.stones[q]==b.turn)++friendN;
            auto rep=b.groupRep[q];
            for(int j=0;j<used;++j)if(seen[j]==rep)return;
            seen[used++]=rep;
            if(b.stones[q]==b.turn){if(b.libs[q]==1)save+=b.groupSize[q];}
            else if(b.libs[q]==1)cap+=b.groupSize[q];
            else if(b.libs[q]==2)pressure+=b.groupSize[q];
        });
        bool eye=adj>0&&friendN==adj&&cap==0&&save==0;
        const bool forcing=cap>0||save>0;
        // Saturate tactical ordering bonuses: large groups must not swamp PV.
        float rank=prior+(forcing?2.5f:0.f)+.55f*std::min(cap,12)+.3f*std::min(save,12)
            +.18f*std::min(pressure,8)-(eye?4.f:0.f);
        return {p,rank,prior,cap,save,pressure,forcing,eye};
    }
    std::vector<Move> moves(const Board& b,const Acc& a,int ttmove,int ply,bool qonly=false) const {
        std::vector<Move> out;out.reserve(qonly?24:P+1);
        std::array<float,P+1> policy{};
        const bool nn=net.loaded&&b.size==19;
        if(!qonly&&nn)policy=net.policy(b,a,true);
        // At a quiescence leaf, only liberties of atari groups can be
        // capture/escape candidates. Do not classify every empty point.
        std::array<bool,P> noisy{};
        if(qonly)for(int p=0;p<P;++p)if(b.stones[p]&&b.libs[p]==1)
            b.neighbors(p,[&](int q){if(!b.stones[q])noisy[q]=true;});
        for(int p=0;p<P;++p)if((!qonly||noisy[p])&&b.on(p)&&!b.stones[p]){
            const int edge=std::min({p%N,p/N,b.size-1-p%N,b.size-1-p/N});
            auto m=classify(b,p,qonly?0.f:nn?policy[p]:float(4-std::abs(edge-3)));
            if(qonly&&!m.forcing)continue;
            if(!qonly){
                m.rank+=float(history[b.turn-1][p])/4096.f;
                if(p==ttmove)m.rank+=10000.f;
                else if(ply<64&&(p==killers[ply][0]||p==killers[ply][1]))m.rank+=1.25f;
            }
            out.push_back(m);
        }
        if(!qonly){
            // Pass always remains a legal candidate. Early passes are ordered
            // late, not removed; winning second pass is handled exactly.
            float prior=nn?policy[PASS]:-7.f;
            float rank=prior+(b.passes==1?0.f:(b.past.size()>size_t(b.size*b.size*3/4)?-.4f:-3.f));
            if(ttmove==PASS)rank+=10000.f;
            out.push_back({PASS,rank,prior,0,0,0,true,false});
        }
        std::sort(out.begin(),out.end(),[](const Move& x,const Move& y){
            return x.rank!=y.rank?x.rank>y.rank:x.p<y.p;
        });return out;
    }
    void update_history(int side,int p,int bonus){
        auto& h=history[side-1][p];bonus=std::clamp(bonus,-1800,1800);
        h+=bonus-h*std::abs(bonus)/8192;h=std::clamp(h,-8192,8192);
    }
    bool winning_second_pass(const Board& b) const{
        return b.passes==1&&b.areaScore()*(b.turn==BLACK?1:-1)>1e-8;
    }
    int qs(const Board& b,const Acc& a,int alpha,int beta,int left,bool counted){
        check();if(!counted)++nodes;++qnodes;
        if(b.passes>=2)return terminal(b);
        if(winning_second_pass(b)){Board next;b.play(PASS,b.turn,next);return -terminal(next);}
        int best=evaluate(b,a);
        // Go has no compulsory capture. This is an approximate bounded
        // tactical extension, not a claim that stand-pat is a proven bound.
        if(left<=0||!b.hasAtari||best>=beta)return best;
        alpha=std::max(alpha,best);
        int tried=0;
        for(const auto& m:moves(b,a,-1,0,true)){
            check();if(tried>=lim.qwidth)break;
            Board next;if(!b.play(m.p,b.turn,next))continue;
            ++tried;const auto child=net.update(a,b,next);
            const int s=-qs(next,child,-beta,-alpha,left-1,false);
            best=std::max(best,s);alpha=std::max(alpha,s);
            if(alpha>=beta)break;
        }
        return best;
    }
    int pvs(const Board& b,const Acc& a,int depth,int alpha,int beta,int ply,int budget){
        check();++nodes;
        if(b.passes>=2)return terminal(b);
        if(depth<=0)return lim.qdepth>0?qs(b,a,alpha,beta,lim.qdepth,true):evaluate(b,a);
        if(winning_second_pass(b)){
            Board next;b.play(PASS,b.turn,next);if(ply==0){rootBest=PASS;rootPartial=PASS;partial=true;}
            return -terminal(next);
        }
        const int orig=alpha;const bool pv=beta-alpha>1;
        const uint64_t key=b.key();auto& slot=tt[key&(tt.size()-1)];
        const Entry old=slot;const bool hit=old.depth>=0&&old.key==key;
        // The selected set can change with policy/history/LMR; use the TT
        // move for ordering only, not selective-score cutoffs.
        const int cap=ply==0?lim.rootWidth:std::max(1,lim.width-(!pv&&depth>=3?2:0));
        int best=-INF,bm=PASS,idx=0,quiet=0,pressureKept=0;
        std::array<int,P+1> quietTried{};int quietN=0;
        float bestPrior=-std::numeric_limits<float>::infinity();
        auto list=moves(b,a,hit?old.move:-1,ply);
        for(auto m:list)if(m.p!=PASS)bestPrior=std::max(bestPrior,m.prior);
        for(auto m:list){
            check();
            const bool special=m.forcing||(hit&&m.p==old.move);
            const bool protectPressure=!special&&m.pressure>=2&&pressureKept<2;
            if(!special&&!protectPressure){
                if(quiet>=cap)continue;
                // A weak learned policy is not a proof: retain a floor of the
                // strongest quiet candidates and never prune captures/escapes.
                if(ply>0&&!pv&&quiet>=std::max(3,cap/2)&&bestPrior-m.prior>3.5f)continue;
            }
            Board next;if(!b.play(m.p,b.turn,next))continue; // lazy board copy
            if(protectPressure)++pressureKept;
            else if(!special)++quiet;
            auto child=net.update(a,b,next);
            int extra=0;
            if(lim.extensions&&budget>0&&depth>=2&&m.p!=PASS&&(m.capture>=3||m.save>=3)){
                extra=1;++extensions;
            }
            const int nd=depth-1+extra,nb=budget-extra;
            int score;
            if(!idx)score=-pvs(next,child,nd,-beta,-alpha,ply+1,nb);
            else{
                int reduction=0;
                if(lim.lmr&&ply>0&&!pv&&depth>=3&&idx>=4&&!special&&!protectPressure&&m.pressure==0&&extra==0){
                    reduction=1+(depth>=5&&idx>=8);reduction=std::min(reduction,std::max(0,nd-1));
                }
                reductions+=reduction>0;
                score=-pvs(next,child,nd-reduction,-alpha-1,-alpha,ply+1,nb);
                if(reduction&&score>alpha){++researches;score=-pvs(next,child,nd,-alpha-1,-alpha,ply+1,nb);}
                if(score>alpha&&score<beta){++researches;score=-pvs(next,child,nd,-beta,-alpha,ply+1,nb);}
            }
            ++idx;
            if(score>best){
                best=score;bm=m.p;if(ply==0){rootBest=bm;rootPartial=bm;partial=true;}
            }
            alpha=std::max(alpha,score);
            if(alpha>=beta){
                ++cutoffs;
                if(!m.forcing&&m.p!=PASS){
                    const int bonus=std::min(1600,90*depth*depth);
                    update_history(b.turn,m.p,bonus);
                    for(int i=0;i<quietN;++i)update_history(b.turn,quietTried[i],-bonus/2);
                    if(ply<64&&killers[ply][0]!=m.p){killers[ply][1]=killers[ply][0];killers[ply][0]=m.p;}
                }
                break;
            }
            if(!m.forcing&&m.p!=PASS)quietTried[quietN++]=m.p;
        }
        if(!idx)return evaluate(b,a);
        if(!hit||depth>=old.depth||ply==0)
            slot={key,depth,best,bm,best<=orig?UPPER:best>=beta?LOWER:EXACT};
        return best;
    }
    Result run(const Board& b){
        Result r;deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(lim.ms);
        if(b.passes>=2)return r;
        if(winning_second_pass(b)){Board next;b.play(PASS,b.turn,next);r.move=PASS;r.score=-terminal(next);return r;}
        auto a=net.init(b);
        for(auto m:moves(b,a,-1,0)){Board next;if(b.play(m.p,b.turn,next)){r.move=m.p;break;}}
        for(int d=1;d<=lim.depth;++d){
            try{
                partial=false;rootBest=r.move;
                int lo=d>=3?std::max(-INF,r.score-750):-INF;
                int hi=d>=3?std::min(INF,r.score+750):INF;
                int s=pvs(b,a,d,lo,hi,0,1);
                if(s<=lo||s>=hi){partial=false;s=pvs(b,a,d,-INF,INF,0,1);}
                r.move=rootBest;r.score=s;r.depth=d;
                if(std::abs(s)>=20000)break;
            }catch(const Stop&){
                if(r.depth==0&&partial)r.move=rootPartial;
                break;
            }
        }
        r.nodes=nodes;r.qnodes=qnodes;r.cutoffs=cutoffs;r.reductions=reductions;r.researches=researches;r.extensions=extensions;
        return r;
    }
};
}
