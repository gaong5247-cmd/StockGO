#pragma once
#include "board.hpp"
#include "nnue_kernels.hpp"
#include "relational.hpp"
#include <fstream>
#include <string>
#include <limits>
#include <cstring>
#include <bit>

namespace sg {
constexpr int F=P*8, H=128, D=64, I=2*H+2, SCALE=256;
using Acc = nnue::Accumulator;
static_assert(F == nnue::Features && H == nnue::Half && D == nnue::Hidden && I == nnue::Inputs);
struct Net {
    bool loaded=false;
    bool relational=false;
    bool expressive=false;
    static constexpr int R=nnue::Residual, K=PatternFeatures;
    std::array<float,H> tailLow{},tailHigh{};
    std::array<float,R*D> resW1{},resPacked1{};
    std::array<float,R> resB1{};
    std::array<float,D*R> resW2{},resPacked2{};
    std::array<float,D> resB2{};
    std::array<float,K*D> shapeW{};
    std::array<float,K> shapeB{};
    std::array<float,RelPerPoint> localPolicy{};
    std::array<std::vector<float>,2> localPolicyLut;
    nnue::Backend backend=nnue::choose_backend("auto");
    std::vector<float> hiddenPacked, policyPacked;
    std::array<float,nnue::MovePad> policyBiasPadded{};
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
        expressive=std::memcmp(magic,"SGNNUE03",8)==0;
        relational=expressive||std::memcmp(magic,"SGNNUE02",8)==0;
        if(!relational&&std::memcmp(magic,"SGNNUE01",8)!=0)throw std::runtime_error("bad NNUE magic");
        uint32_t dims[4];read(in,dims,4);
        if(dims[0]!=uint32_t(F+(relational?RelFeatures:0))||dims[1]!=H||dims[2]!=D||dims[3]!=SCALE)
            throw std::runtime_error("incompatible NNUE dimensions");
        weights.resize((F+(relational?RelFeatures:0))*H);read(in,weights.data(),weights.size());read(in,bias.data(),H);
        read(in,hiddenW.data(),hiddenW.size());read(in,hiddenB.data(),D);
        read(in,valueW.data(),D);read(in,&valueB,1);read(in,scoreW.data(),D);read(in,&scoreB,1);
        read(in,policyW.data(),policyW.size());read(in,policyB.data(),P+1);
        localPolicy.fill(0);if(relational)read(in,localPolicy.data(),RelPerPoint);
        if(expressive){
            read(in,tailLow.data(),H);read(in,tailHigh.data(),H);
            read(in,resW1.data(),R*D);read(in,resB1.data(),R);
            read(in,resW2.data(),D*R);read(in,resB2.data(),D);
            read(in,shapeW.data(),K*D);read(in,shapeB.data(),K);
        }
        if(in.peek()!=std::char_traits<char>::eof())throw std::runtime_error("trailing NNUE data");
        auto finite=[](const auto& v){return std::all_of(v.begin(),v.end(),[](float x){return std::isfinite(x);});};
        if(!finite(hiddenW)||!finite(hiddenB)||!finite(valueW)||!finite(scoreW)||
           !finite(policyW)||!finite(policyB)||!finite(localPolicy)||!std::isfinite(valueB)||!std::isfinite(scoreB))
            throw std::runtime_error("invalid NNUE floats");
        if(expressive&&(!finite(tailLow)||!finite(tailHigh)||!finite(resW1)||!finite(resB1)||
           !finite(resW2)||!finite(resB2)||!finite(shapeW)||!finite(shapeB)||
           std::any_of(tailLow.begin(),tailLow.end(),[](float x){return std::abs(x)>.5f;})||
           std::any_of(tailHigh.begin(),tailHigh.end(),[](float x){return std::abs(x)>.5f;})))
            throw std::runtime_error("invalid expressive NNUE floats");
        loaded=true;prepare();
    }
    void prepare(){
        // Transpose dense heads once at load time. The on-disk format does not change.
        hiddenPacked.resize(I*D);
        if(expressive){
            for(int j=0;j<D;++j)for(int i=0;i<R;++i)resPacked1[j*R+i]=resW1[i*D+j];
            for(int j=0;j<R;++j)for(int i=0;i<D;++i)resPacked2[j*D+i]=resW2[i*R+j];
        }
        policyPacked.assign(D*nnue::MovePad,0.0f);
        for(int j=0;j<I;++j)for(int i=0;i<D;++i)
            hiddenPacked[j*D+i]=hiddenW[i*I+j];
        for(int j=0;j<D;++j)for(int p=0;p<=P;++p)
            policyPacked[j*nnue::MovePad+p]=policyW[p*D+j];
        std::copy(policyB.begin(),policyB.end(),policyBiasPadded.begin());
        if(relational)for(int view=0;view<2;++view){
            localPolicyLut[view].resize(1<<RelPerPoint);
            for(int mask=0;mask<(1<<RelPerPoint);++mask){
                float v=0;for(int j=0;j<RelPerPoint;++j)if(mask&(1u<<((j+6*view)%RelPerPoint)))v+=localPolicy[j];
                localPolicyLut[view][mask]=v;
            }
        }
    }
    void change(Acc& a,const uint8_t* old,const uint8_t* now) const {
#ifdef SG_HAVE_AVX2
        if(backend==nnue::Backend::Avx2){nnue::update_avx2(a,weights.data(),old,now);return;}
#endif
        nnue::update_scalar(a,weights.data(),old,now);
    }
    void local_delta(Acc& a,int p,uint16_t fresh) const {
        const auto old=a.local[p];if(old==fresh)return;
        const auto* w=weights.data()+F*H;
#ifdef SG_HAVE_AVX2
        if(backend==nnue::Backend::Avx2)nnue::add_local_avx2(a,w,p,old,fresh);
        else
#endif
        nnue::add_local_scalar(a,w,p,old,fresh);
        a.local[p]=fresh;
    }
    void local_update(Acc& a,const Board& old,const Board& now) const {
        std::array<bool,P> dirty{};
        auto mark=[&](int p){if(!dirty[p]){dirty[p]=true;local_delta(a,p,local_flags(now,p));}};
        for(int p=0;p<P;++p)if(old.feature[p]!=now.feature[p]){
            mark(p);now.neighbors(p,mark);
        }
    }
    void add_local_policy(const Board& b,const Acc& a,std::array<float,P+1>& out,bool candidatesOnly) const {
        if(!relational)return;
        const auto& lut=localPolicyLut[b.turn-1];
        for(int p=0;p<P;++p){
            if(candidatesOnly&&b.stones[p])continue;
            out[p]+=lut[a.local[p]];
        }
    }
    void add_shape_policy(const Board& b,const Acc& a,const std::array<float,D>& z,std::array<float,P+1>& out,bool candidatesOnly) const{
        if(!expressive)return;
        auto w=shapeB;
        for(int k=0;k<K;++k)for(int j=0;j<D;++j)w[k]+=shapeW[k*D+j]*z[j];
        // 4 six-bit groups + 4 neutral bits. Subset LUT avoids per-point dense products.
        float lut[4][64]{},neutral[16]{};
        for(int group=0;group<4;++group)for(unsigned m=1;m<64;++m){
            unsigned bit=std::countr_zero(m);
            lut[group][m]=lut[group][m&(m-1)]+w[group*6+bit];
        }
        for(unsigned m=1;m<16;++m)neutral[m]=neutral[m&(m-1)]+w[24+std::countr_zero(m)];
        for(int p=0;p<P;++p){
            if(candidatesOnly&&b.stones[p])continue;
            unsigned old=a.local[p];if(b.turn==WHITE)old=((old>>6)|(old<<6))&4095u;
            unsigned fresh=shape_flags(b,p);
            out[p]+=lut[0][old&63]+lut[1][old>>6]+lut[2][fresh&63]+lut[3][(fresh>>6)&63]+neutral[fresh>>12];
        }
    }
    Acc init(const Board& b) const {
        Acc a;if(!loaded||b.size!=19)return a;
        for(auto& side:a.a)for(int j=0;j<H;++j)side[j]=bias[j];
        const std::array<uint8_t,P> empty{};
        change(a,empty.data(),b.feature.data());
        if(relational)for(int p=0;p<P;++p)local_delta(a,p,local_flags(b,p));
        return a;
    }
    Acc update(const Acc& prev,const Board& old,const Board& now) const {
        Acc a=prev;if(!loaded||now.size!=19)return a;
        change(a,old.feature.data(),now.feature.data());
        if(relational)local_update(a,old,now);
        return a;
    }
    std::array<float,D> hidden(const Board& b,const Acc& a) const {
        alignas(32) std::array<float,I> x{};int view=b.turn-1;
#ifdef SG_HAVE_AVX2
        if(backend==nnue::Backend::Avx2){
            if(expressive)nnue::activate_expressive_avx2(a,view,tailLow.data(),tailHigh.data(),x.data());
            else nnue::activate_avx2(a,view,x.data());
        }else
#endif
        if(expressive){
            for(int side=0;side<2;++side)for(int j=0;j<H;++j){
                float raw=float(a.a[side==0?view:1-view][j])/SCALE;
                x[side*H+j]=std::clamp(raw,0.f,1.f)+tailLow[j]*std::clamp(raw,-3.f,0.f)+tailHigh[j]*std::clamp(raw-1.f,0.f,3.f);
            }
        }else nnue::activate_scalar(a,view,x.data());
        x[2*H]=std::clamp(float((b.turn==WHITE?b.komi:-b.komi)/20.0),-4.0f,4.0f);
        x[2*H+1]=b.passes>0?1.0f:0.0f;
        std::array<float,D> z{};
#ifdef SG_HAVE_AVX2
        if(backend==nnue::Backend::Avx2&&!hiddenPacked.empty()){
            nnue::hidden_avx2(x.data(),hiddenPacked.data(),hiddenB.data(),z.data());
        }else
#endif
        for(int i=0;i<D;++i){
            float v=hiddenB[i];for(int j=0;j<I;++j)v+=hiddenW[i*I+j]*x[j];
            z[i]=std::clamp(v,0.0f,1.0f);
        }
        if(expressive){
            std::array<float,D> out{};
#ifdef SG_HAVE_AVX2
            if(backend==nnue::Backend::Avx2)nnue::residual_avx2(z.data(),resPacked1.data(),resB1.data(),resPacked2.data(),resB2.data(),out.data());
            else
#endif
            {
                std::array<float,R> r{};
                for(int i=0;i<R;++i){float v=resB1[i];for(int j=0;j<D;++j)v+=resW1[i*D+j]*z[j];r[i]=std::clamp(v,0.f,1.f);}
                for(int i=0;i<D;++i){float v=resB2[i];for(int j=0;j<R;++j)v+=resW2[i*R+j]*r[j];out[i]=z[i]+std::clamp(v,-1.f,1.f);}
            }
            return out;
        }
        return z;
    }
    int eval(const Board& b,const Acc& a) const {
        if(!loaded||b.size!=19)return int(9000*std::tanh(b.heuristic()/14.0));
        auto z=hidden(b,a);float v=valueB,s=scoreB;
        for(int i=0;i<D;++i){v+=valueW[i]*z[i];s+=scoreW[i]*z[i];}
        return int(9900*(0.9f*std::tanh(v)+0.1f*std::tanh(s)));
    }
    std::array<float,P+1> policy(const Board& b,const Acc& a,bool candidatesOnly=false) const {
        std::array<float,P+1> out{};
        if(!loaded||b.size!=19)return out;
        auto z=hidden(b,a);
#ifdef SG_HAVE_AVX2
        if(backend==nnue::Backend::Avx2&&!policyPacked.empty()){
            nnue::policy_avx2(z.data(),policyPacked.data(),policyBiasPadded.data(),candidatesOnly?b.stones.data():nullptr,out.data());
            add_local_policy(b,a,out,candidatesOnly);add_shape_policy(b,a,z,out,candidatesOnly);return out;
        }
#endif
        for(int p=0;p<=P;++p){
            if(candidatesOnly&&p<P&&b.stones[p])continue;
            float s=policyB[p];for(int j=0;j<D;++j)s+=policyW[p*D+j]*z[j];out[p]=s;
        }
        add_local_policy(b,a,out,candidatesOnly);add_shape_policy(b,a,z,out,candidatesOnly);return out;
    }
};
}
