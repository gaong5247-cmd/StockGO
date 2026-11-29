#pragma once
#include "board.hpp"
#include <fstream>
#include <string>
#include <limits>
#include <cstring>

namespace sg {
constexpr int F=P*8, H=128, D=64, I=2*H+2, SCALE=256;
struct Acc { std::array<std::array<int32_t,H>,2> a{}; };
struct Net {
    bool loaded=false;
    std::vector<int16_t> weights;
    std::array<int16_t,H> bias{};
    std::array<float,D*I> hiddenW{};
    std::array<float,D> hiddenB{};
    std::array<float,D> valueW{},scoreW{};
    float valueB=0,scoreB=0;
    std::array<float,(P+1)*D> policyW{};
    std::array<float,P+1> policyB{};
    template<class T> static void read(std::istream& in,T* p,size_t n){
        if(!in.read(reinterpret_cast<char*>(p),static_cast<std::streamsize>(sizeof(T)*n)))
            throw std::runtime_error("truncated NNUE file");
    }
    void load(const std::string& path){
        std::ifstream in(path,std::ios::binary);
        if(!in)throw std::runtime_error("cannot open NNUE: "+path);
        char magic[8];read(in,magic,8);
        if(std::memcmp(magic,"SGNNUE01",8)!=0)throw std::runtime_error("bad NNUE magic");
        uint32_t dims[4];read(in,dims,4);
        if(dims[0]!=F||dims[1]!=H||dims[2]!=D||dims[3]!=SCALE)
            throw std::runtime_error("incompatible NNUE dimensions");
        weights.resize(F*H);read(in,weights.data(),weights.size());read(in,bias.data(),H);
        read(in,hiddenW.data(),hiddenW.size());read(in,hiddenB.data(),D);
        read(in,valueW.data(),D);read(in,&valueB,1);read(in,scoreW.data(),D);read(in,&scoreB,1);
        read(in,policyW.data(),policyW.size());read(in,policyB.data(),P+1);
        if(in.peek()!=std::char_traits<char>::eof())throw std::runtime_error("trailing NNUE data");
        auto finite=[](const auto& v){return std::all_of(v.begin(),v.end(),[](float x){return std::isfinite(x);});};
        if(!finite(hiddenW)||!finite(hiddenB)||!finite(valueW)||!finite(scoreW)||
           !finite(policyW)||!finite(policyB)||!std::isfinite(valueB)||!std::isfinite(scoreB))
            throw std::runtime_error("invalid NNUE floats");
        loaded=true;
    }
    void delta(Acc& a,int p,int code,int sign) const {
        if(!code)return;
        for(int view=0;view<2;++view){
            int idx=p*8+((code-1+4*view)%8);
            const auto* w=weights.data()+idx*H;
            for(int j=0;j<H;++j)a.a[view][j]+=sign*int(w[j]);
        }
    }
    Acc init(const Board& b) const {
        Acc a;if(!loaded||b.size!=19)return a;
        for(auto& x:a.a)for(int j=0;j<H;++j)x[j]=bias[j];
        for(int p=0;p<P;++p)delta(a,p,b.feature[p],1);
        return a;
    }
    Acc update(const Acc& prev,const Board& old,const Board& now) const {
        Acc a=prev;if(!loaded||now.size!=19)return a;
        for(int p=0;p<P;++p)if(old.feature[p]!=now.feature[p]){
            delta(a,p,old.feature[p],-1);delta(a,p,now.feature[p],1);
        }
        return a;
    }
    std::array<float,D> hidden(const Board& b,const Acc& a) const {
        std::array<float,I> x{};int view=b.turn-1;
        for(int j=0;j<H;++j){
            x[j]=std::clamp(a.a[view][j]/float(SCALE),0.0f,1.0f);
            x[H+j]=std::clamp(a.a[1-view][j]/float(SCALE),0.0f,1.0f);
        }
        x[2*H]=std::clamp(float((b.turn==WHITE?b.komi:-b.komi)/20.0),-4.0f,4.0f);
        x[2*H+1]=b.passes>0?1.0f:0.0f;
        std::array<float,D> z{};
        for(int i=0;i<D;++i){
            float v=hiddenB[i];for(int j=0;j<I;++j)v+=hiddenW[i*I+j]*x[j];
            z[i]=std::clamp(v,0.0f,1.0f);
        }
        return z;
    }
    int eval(const Board& b,const Acc& a) const {
        if(!loaded||b.size!=19)return int(9000*std::tanh(b.heuristic()/14.0));
        auto z=hidden(b,a);float v=valueB,s=scoreB;
        for(int i=0;i<D;++i){v+=valueW[i]*z[i];s+=scoreW[i]*z[i];}
        return int(9900*(0.9f*std::tanh(v)+0.1f*std::tanh(s)));
    }
    std::array<float,P+1> policy(const Board& b,const Acc& a) const {
        std::array<float,P+1> out{};
        if(!loaded||b.size!=19)return out;
        auto z=hidden(b,a);
        for(int p=0;p<=P;++p){
            float s=policyB[p];for(int j=0;j<D;++j)s+=policyW[p*D+j]*z[j];out[p]=s;
        }
        return out;
    }
};
}
