#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace sg {
constexpr int N=19, P=N*N, PASS=P, BLACK=1, WHITE=2;
inline int other(int c){return 3-c;}
inline uint64_t mix(uint64_t x){
    x+=0x9e3779b97f4a7c15ULL; x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL; return x^(x>>31);
}
inline uint64_t stoneKey(int p,int c){return mix(1+2*p+c);}
struct Group { std::vector<int> stones, liberties; };
struct Board {
    int size=19, turn=BLACK, passes=0;
    double komi=7.5;
    std::array<uint8_t,P> stones{}, feature{};
    std::array<uint16_t,P> libs{}, groupSize{},groupRep{};
    bool hasAtari=false;
    uint64_t hash=0, path=0;
    std::vector<uint64_t> past{0};

    explicit Board(int n=19,double k=7.5):size(n),komi(k){
        if(n<2||n>19) throw std::invalid_argument("board size");
    }
    bool on(int p) const{return p>=0&&p<P&&p%N<size&&p/N<size;}
    template<class F> void neighbors(int p,F f) const {
        int x=p%N,y=p/N;
        if(x>0)f(p-1); if(x+1<size)f(p+1);
        if(y>0)f(p-N); if(y+1<size)f(p+N);
    }
    Group collect(int p) const {
        Group g; std::array<bool,P> seen{};
        if(!on(p)||!stones[p])return g;
        int c=stones[p]; seen[p]=true; g.stones.push_back(p);
        for(size_t i=0;i<g.stones.size();++i){
            neighbors(g.stones[i],[&](int q){
                if(seen[q])return;
                if(stones[q]==c){seen[q]=true;g.stones.push_back(q);}
                else if(!stones[q]){seen[q]=true;g.liberties.push_back(q);}
            });
        }
        return g;
    }
    void refresh(){
        libs.fill(0);groupSize.fill(0);groupRep.fill(0);feature.fill(0);hasAtari=false;
        for(int p=0;p<P;++p)if(stones[p]&&!groupSize[p]){
            auto g=collect(p);hasAtari|=g.liberties.size()==1;
            for(int q:g.stones){
                groupRep[q]=uint16_t(p+1);
                libs[q]=static_cast<uint16_t>(g.liberties.size());
                groupSize[q]=static_cast<uint16_t>(g.stones.size());
                feature[q]=static_cast<uint8_t>((stones[q]-1)*4+std::clamp<int>(libs[q],1,4));
            }
        }
    }
    // Positional superko; pass is explicitly exempt. Reject suicide.
    // Construct on a copy, so illegal moves never mutate the input.
    bool play(int p,int c,Board& out) const {
        if(c!=BLACK&&c!=WHITE)return false;
        if(p==PASS){
            out=*this;out.turn=other(c);++out.passes;
            out.path=mix(path^mix(1000+c));return true;
        }
        if(!on(p)||stones[p])return false;
        bool possible=false;
        neighbors(p,[&](int q){
            if(!stones[q]||(stones[q]==c&&libs[q]>1)||
                (stones[q]==other(c)&&libs[q]==1))possible=true;
        });
        if(!possible)return false;
        out=*this;out.stones[p]=static_cast<uint8_t>(c);out.hash^=stoneKey(p,c);
        neighbors(p,[&](int q){
            // The new move can only remove the last liberty of an adjacent
            // enemy group that had one liberty before the move.
            if(out.stones[q]!=other(c)||libs[q]!=1)return;
            auto g=collect(q);
            for(int s:g.stones){
                out.stones[s]=0;out.hash^=stoneKey(s,other(c));
            }
        });
        if(std::find(past.begin(),past.end(),out.hash)!=past.end())return false;
        out.turn=other(c);out.passes=0;out.past.push_back(out.hash);
        out.path=mix(path^out.hash^mix(1000+c));
        out.refresh();return true;
    }
    uint64_t key() const {
        // Include history, side, consecutive passes, size and komi.
        return mix(hash^path^mix(turn+8*passes+32*size)^mix(static_cast<uint64_t>(
          static_cast<int64_t>(std::llround(komi*1000)))));
    }
    double areaScore() const {
        int black=0,white=0;std::array<bool,P> seen{};
        for(int p=0;p<P;++p)if(on(p)){
            if(stones[p]==BLACK){++black;continue;}
            if(stones[p]==WHITE){++white;continue;}
            if(seen[p])continue;
            std::vector<int> region{p};seen[p]=true;int borders=0;
            for(size_t i=0;i<region.size();++i)neighbors(region[i],[&](int q){
                if(stones[q])borders|=1<<stones[q];
                else if(!seen[q]){seen[q]=true;region.push_back(q);}
            });
            if(borders==(1<<BLACK))black+=static_cast<int>(region.size());
            if(borders==(1<<WHITE))white+=static_cast<int>(region.size());
        }
        return black-white-komi;
    }
    double heuristic() const {
        // Local influence rather than assigning an entire empty board
        // to the first stone. Deliberately only a baseline.
        double s=-komi;
        for(int p=0;p<P;++p)if(on(p)){
            if(stones[p]){
                s+=(stones[p]==BLACK?1:-1)*(1.0+(libs[p]==1?-0.85:0.10*std::min<int>(libs[p],4)));
                continue;
            }
            int influence=0;
            for(int dy=-2;dy<=2;++dy)for(int dx=-2;dx<=2;++dx){
                int d=std::abs(dx)+std::abs(dy);if(!d||d>2)continue;
                int x=p%N+dx,y=p/N+dy;
                if(x<0||y<0||x>=size||y>=size)continue;
                auto c=stones[y*N+x];influence+=(c==BLACK?1:c==WHITE?-1:0)*(3-d);
            }
            s+=0.45*std::tanh(influence/3.0);
        }
        return s*(turn==BLACK?1:-1);
    }
};
}
