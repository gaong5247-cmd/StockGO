#pragma once
#include "net.hpp"
#include <chrono>
#include <iostream>
#include <tuple>

namespace sg {
constexpr int INF=30000;
enum Bound:uint8_t {EXACT,LOWER,UPPER};
struct Entry {uint64_t key=0;int depth=-1,score=0,move=PASS;Bound bound=EXACT;};
struct Limits {int ms=1000,depth=6,rootWidth=24,width=10;uint64_t nodes=50000;bool lmr=false;int qdepth=1,qwidth=5;bool extensions=true;};
struct Result {int move=PASS,score=0,depth=0;uint64_t nodes=0,qnodes=0,cutoffs=0,reductions=0,researches=0,extensions=0;};
struct Search {
    const Net& net;Limits lim;
    std::vector<Entry> tt=std::vector<Entry>(1<<16);
    std::array<std::array<int,P+1>,2> history{};
    uint64_t nodes=0;int rootBest=PASS;
    std::chrono::steady_clock::time_point deadline;
    struct Stop{};
    explicit Search(const Net& n,Limits l):net(n),lim(l){}
    void check(){
        if(nodes>=lim.nodes||std::chrono::steady_clock::now()>=deadline)throw Stop{};
    }
    struct Candidate {int move;float rank;bool tactical;};
    std::vector<Candidate> candidates(const Board& b,const Acc& a) const {
        auto pol=net.policy(b,a,true);bool nn=net.loaded&&b.size==19;
        std::vector<Candidate> v;
        for(int p=0;p<P;++p)if(b.on(p)&&!b.stones[p]){
            int friendly=0,enemy=0,empty=0,capture=0,save=0,adj=0;
            b.neighbors(p,[&](int q){
                ++adj;
                if(!b.stones[q])++empty;
                else if(b.stones[q]==b.turn){++friendly;if(b.libs[q]==1)save+=b.groupSize[q];}
                else {++enemy;if(b.libs[q]==1)capture+=b.groupSize[q];}
            });
            bool tactical=capture>0||save>0;
            int x=p%N,y=p/N,edge=std::min({x,y,b.size-1-x,b.size-1-y});
            float rank=nn?pol[p]:float(4-std::abs(edge-3))+0.7f*enemy+0.25f*friendly;
            if(!nn&&friendly==adj&&adj>0)rank-=12;
            if(!nn&&empty==0&&capture==0&&friendly==0)rank-=20;
            rank+=tactical?4.0f+0.35f*capture+0.2f*save:0.0f;
            v.push_back({p,rank,tactical});
        }
        v.push_back({PASS,nn?pol[PASS]:-12.0f,true});
        std::sort(v.begin(),v.end(),[](const Candidate& a,const Candidate& b){
            return a.rank!=b.rank?a.rank>b.rank:a.move<b.move;
        });
        return v;
    }
    struct Child {int move;float rank;bool tactical;Board board;};
    std::vector<Child> children(const Board& b,const Acc& a,int cap,int ttmove){
        std::vector<Child> out;int quiet=0;
        for(auto c:candidates(b,a)){
            check();
            if(!c.tactical&&quiet>=cap)continue;
            Board next;
            if(!b.play(c.move,b.turn,next))continue;
            if(!c.tactical)++quiet;
            // TT/history only reorder the selected candidate set, never change it.
            float order=c.rank+(c.move==ttmove?100000.0f:0.0f)+
                float(history[b.turn-1][c.move])/8192.0f;
            out.push_back({c.move,order,c.tactical,std::move(next)});
        }
        std::sort(out.begin(),out.end(),[](const Child& a,const Child& b){
            return a.rank!=b.rank?a.rank>b.rank:a.move<b.move;
        });
        return out;
    }
    int terminal(const Board& b) const {
        double d=b.areaScore()*(b.turn==BLACK?1:-1);
        if(std::abs(d)<1e-8)return 0;
        return (d>0?1:-1)*(20000+int(std::min(1000.0,std::abs(d)*2)));
    }
    int pvs(const Board& b,const Acc& a,int depth,int alpha,int beta,int ply){
        check();++nodes;
        if(b.passes>=2)return terminal(b);
        if(depth<=0)return net.eval(b,a);
        int orig=alpha;uint64_t k=b.key();
        Entry old=tt[k&(tt.size()-1)];bool hit=old.depth>=0&&old.key==k;
        if(ply>0&&hit&&old.depth>=depth&&!lim.lmr){
            if(old.bound==EXACT)return old.score;
            if(old.bound==LOWER&&old.score>=beta)return old.score;
            if(old.bound==UPPER&&old.score<=alpha)return old.score;
        }
        auto moves=children(b,a,ply==0?lim.rootWidth:lim.width,hit?old.move:-1);
        int best=-INF,bm=PASS,idx=0;
        for(const auto& m:moves){
            auto child=net.update(a,b,m.board);int score;
            if(idx==0)score=-pvs(m.board,child,depth-1,-beta,-alpha,ply+1);
            else{
                // Experimental LMR off by default; never reduce tactical moves/pass.
                bool reduce=lim.lmr&&ply>0&&depth>=3&&idx>=5&&!m.tactical;
                score=-pvs(m.board,child,depth-1-int(reduce),-alpha-1,-alpha,ply+1);
                if(reduce&&score>alpha)
                    score=-pvs(m.board,child,depth-1,-alpha-1,-alpha,ply+1);
                if(score>alpha&&score<beta)
                    score=-pvs(m.board,child,depth-1,-beta,-alpha,ply+1);
            }
            ++idx;
            if(score>best){best=score;bm=m.move;if(ply==0)rootBest=bm;}
            alpha=std::max(alpha,score);
            if(alpha>=beta){
                int& h=history[b.turn-1][m.move];h=std::min(32768,h+depth*depth);break;
            }
        }
        if(moves.empty())return net.eval(b,a);
        // Root search uses a different width, so do not reuse its bounds internally.
        if(ply>0||!hit)tt[k&(tt.size()-1)]={k,ply==0?0:depth,best,bm,
            best<=orig?UPPER:best>=beta?LOWER:EXACT};
        return best;
    }
    Result run(const Board& b){
        Result r;nodes=0;history={};std::fill(tt.begin(),tt.end(),Entry{});
        deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(lim.ms);
        if(b.passes>=2)return r;
        auto a=net.init(b);
        // Always retain a verified legal fallback even if depth 1 times out.
        for(auto c:candidates(b,a)){Board next;if(b.play(c.move,b.turn,next)){r.move=c.move;break;}}
        for(int d=1;d<=lim.depth;++d){
            try{
                int lo=d>=3?std::max(-INF,r.score-500):-INF;
                int hi=d>=3?std::min(INF,r.score+500):INF;
                rootBest=r.move;int score=pvs(b,a,d,lo,hi,0);
                if(score<=lo||score>=hi){rootBest=r.move;score=pvs(b,a,d,-INF,INF,0);}
                r.move=rootBest;r.score=score;r.depth=d;r.nodes=nodes;
                if(std::abs(score)>=20000)break;
            }catch(const Stop&){break;}
        }
        r.nodes=nodes;return r;
    }
};
}
