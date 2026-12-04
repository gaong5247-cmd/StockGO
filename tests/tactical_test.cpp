#include "tactical_search.hpp"
#include <random>
#include <memory>
#include <stdexcept>
using namespace sg;
void must(bool x,const char* m){if(!x)throw std::runtime_error(m);}
// Independent old capture/suicide procedure, retained as differential oracle.
bool reference(const Board& src,int p,int c,Board& out){
    if(p==PASS)return src.play(p,c,out);
    if(!src.on(p)||src.stones[p])return false;
    out=src;out.stones[p]=uint8_t(c);out.hash^=stoneKey(p,c);
    out.neighbors(p,[&](int q){
        if(out.stones[q]!=other(c))return;
        auto g=out.collect(q);
        if(g.liberties.empty())for(int s:g.stones){out.stones[s]=0;out.hash^=stoneKey(s,other(c));}
    });
    if(out.collect(p).liberties.empty())return false;
    if(std::find(src.past.begin(),src.past.end(),out.hash)!=src.past.end())return false;
    out.turn=other(c);out.passes=0;out.past.push_back(out.hash);out.path=mix(src.path^out.hash^mix(1000+c));
    out.refresh();return true;
}
int main(int argc,char** argv){
    try{
        std::mt19937 rng(2026);size_t tested=0;
        for(int size:{5,9,19})for(int game=0;game<3;++game){
            Board b(size,7.5);
            for(int ply=0;ply<2*size*size;++ply){
                int chosen=-1;Board chosenBoard;
                for(int trial=0;trial<20;++trial){
                    int p=int(rng()%unsigned(size*size));p=(p/size)*N+p%size;
                    Board fast,slow;bool x=b.play(p,b.turn,fast),y=reference(b,p,b.turn,slow);
                    must(x==y,"rule legality mismatch");++tested;
                    if(x){
                        must(fast.stones==slow.stones&&fast.hash==slow.hash&&fast.feature==slow.feature&&fast.libs==slow.libs&&fast.groupRep==slow.groupRep,"board state mismatch");
                        if(chosen<0){chosen=p;chosenBoard=std::move(fast);}
                    }
                }
                if(chosen<0)break;
                b=std::move(chosenBoard);
            }
        }
        Net n;Limits lim;lim.ms=1000;lim.depth=3;lim.nodes=2000;lim.lmr=true;
        Board b(9,0),next;
        // Construct an atari with a unique immediately capturable enemy.
        for(auto [p,c]:std::array<std::pair<int,int>,4>{{{N+1,WHITE},{1,BLACK},{N,BLACK},{N+2,BLACK}}}){
            must(b.play(p,c,next),"atari setup");b=next;
        }
        b.turn=BLACK;TacticalSearch ts(n,lim);
        auto m=ts.classify(b,2*N+1,0);
        must(m.capture==1&&m.forcing,"capture classification");
        auto r=ts.run(b);must(r.nodes<=lim.nodes&&b.play(r.move,b.turn,next),"legal bounded search");
        // A winning second pass is an actual game-ending choice, never a null move.
        Board finished(9,0);must(finished.play(4*N+4,BLACK,next),"pass setup");finished=next;
        must(finished.play(PASS,WHITE,next),"opponent pass");finished=next;
        TacticalSearch end(n,lim);auto pass=end.run(finished);
        must(pass.move==PASS&&pass.score>=20000,"winning second pass not selected");
        must(finished.play(PASS,BLACK,next)&&next.passes==2&&next.areaScore()>0,"terminal pass");
        // Explicit small node/time cap still yields a legal move.
        lim.nodes=1;Board start(19);TacticalSearch shortSearch(n,lim);auto a=shortSearch.run(start);
        must(a.nodes<=1&&start.play(a.move,start.turn,next),"one node fallback");
        std::cout<<"PASS "<<tested<<" board differential cases; capture, pass, search limits\n";
        if(argc>1){
            auto net=std::make_unique<Net>();net->load(argv[1]);
            Board pos(19);std::vector<Board> positions;std::mt19937 rgen(124);
            for(int i=0;i<160;++i){
                int start=int(rgen()%P);bool found=false;
                for(int j=0;j<P;++j)if(pos.play((start+j*37)%P,pos.turn,next)){pos=next;found=true;break;}
                if(!found)break;
                if(i%20==15)positions.push_back(pos);
            }
            Limits l;l.ms=100;l.nodes=50000;l.depth=6;
            for(int mode=0;mode<2;++mode){
                uint64_t nodes=0,qnodes=0,cutoffs=0,reductions=0,extensions=0;int depth=0;
                for(const auto& p:positions){
                    Result result;
                    if(mode==0){l.lmr=false;Search s(*net,l);result=s.run(p);}
                    else{l.lmr=true;TacticalSearch s(*net,l);result=s.run(p);}
                    must(p.play(result.move,p.turn,next),"benchmark illegal move");
                    nodes+=result.nodes;depth+=result.depth;qnodes+=result.qnodes;
                    cutoffs+=result.cutoffs;reductions+=result.reductions;extensions+=result.extensions;
                }
                std::cout<<(mode?"TACTICAL":"CLASSIC")<<" positions="<<positions.size()
                    <<" mean_nodes="<<double(nodes)/positions.size()<<" mean_depth="<<double(depth)/positions.size()
                    <<" qnodes="<<qnodes<<" cuts="<<cutoffs<<" reductions="<<reductions<<" extensions="<<extensions<<"\n";
            }
        }
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
