#include "search.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace sg;

namespace {
void verify(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
void synthetic(Net& n,bool rel=false,bool expr=false) {
    std::mt19937 r(72413);
    n.loaded = true; n.relational=rel;n.expressive=expr;
    n.weights.resize((F+(rel?RelFeatures:0))*H);
    // Deliberately broad int16 weights exercise safe 32-bit arithmetic.
    for (auto& w : n.weights) w = int16_t(int(r()%65536)-32768);
    for (auto& w : n.bias) w = int16_t(int(r()%1024)-512);
    auto fill = [&](auto& v) {
        for (auto& w : v) w = float(int(r()%2001)-1000)/12000.0f;
    };
    fill(n.hiddenW); fill(n.hiddenB); fill(n.valueW); fill(n.scoreW);
    fill(n.policyW); fill(n.policyB);
    n.localPolicy.fill(0);if(rel)fill(n.localPolicy);
    if(expr){fill(n.tailLow);fill(n.tailHigh);fill(n.resW1);fill(n.resB1);fill(n.resW2);fill(n.resB2);fill(n.shapeW);fill(n.shapeB);}
    n.prepare();
}
std::vector<Board> positions() {
    std::mt19937 r(9413);
    std::vector<Board> out;
    for (int g=0;g<3;++g) {
        Board a(19, g==0?7.5:g==1?0.5:-3.5);
        out.push_back(a);
        for(int i=0;i<180;++i){
            Board next;
            if(i%47==13) {
                verify(a.play(PASS,a.turn,next),"pass");
            } else {
                int offset=int(r()%P);bool found=false;
                for(int j=0;j<P;++j)
                    if(a.play((offset+j*37)%P,a.turn,next)){found=true;break;}
                if(!found)verify(a.play(PASS,a.turn,next),"fallback pass");
            }
            a=std::move(next);out.push_back(a);
        }
    }
    return out;
}
void parity(Net& net,const std::vector<Board>& boards) {
    const bool have=nnue::avx2_available();
    Acc last{};
    for(size_t i=0;i<boards.size();++i){
        const auto& b=boards[i];
        net.backend=nnue::Backend::Scalar;
        auto a=net.init(b);
        if(i%181){auto u=net.update(last,boards[i-1],b);verify(u.a==a.a&&u.local==a.local,"scalar increment mismatch");}
        auto z=net.hidden(b,a);
        auto v=net.eval(b,a);
        auto p=net.policy(b,a);
        auto c=net.policy(b,a,true);
        if(have) {
            net.backend=nnue::Backend::Avx2;
            auto aa=net.init(b);
            verify(a.a==aa.a&&a.local==aa.local,"AVX2 accumulator differs");
            if(i%181){auto u=net.update(last,boards[i-1],b);verify(u.a==aa.a&&u.local==aa.local,"AVX2 increment mismatch");}
            verify(net.hidden(b,aa)==z,"AVX2 hidden mismatch");
            verify(net.eval(b,aa)==v,"AVX2 evaluation mismatch");
            verify(net.policy(b,aa)==p,"AVX2 full policy mismatch");
            verify(net.policy(b,aa,true)==c,"AVX2 masked policy mismatch");
        }
        for(int j=0;j<=P;++j)
            verify(c[j]==((j<P&&b.stones[j])?0.0f:p[j]),"candidate policy mismatch");
        last=a;
    }
    if(!have) {
        bool rejected=false;
        try { (void)nnue::choose_backend("avx2"); } catch(const std::runtime_error&) {rejected=true;}
        verify(rejected,"unsupported AVX2 was accepted");
    }
    std::cout<<"PASS "<<boards.size()<<" positions: full/incremental accumulators, hidden, eval, policy, masked policy; "<<
       (have?"AVX2 vs scalar exact":"portable scalar only")<<"\n";
}

template<class Fn>
double bench(const char* label,int n,Fn fn){
    const auto start=std::chrono::steady_clock::now();
    double checksum=0;
    for(int i=0;i<n;++i)checksum+=fn(i);
    double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    std::cout<<label<<" "<<(seconds*1e9/n)<<" ns/op checksum "<<checksum<<"\n";
    return seconds;
}

void benchmark(Net& n,const std::vector<Board>& all) {
    std::vector<Board> b;for(size_t i=0;i<180;i+=3)b.push_back(all[i]);
    std::vector<Acc> a;for(const auto& x:b)a.push_back(n.init(x));
    for(auto mode:{nnue::Backend::Scalar,nnue::Backend::Avx2}) {
        if(mode==nnue::Backend::Avx2&&!nnue::avx2_available())continue;
        n.backend=mode;
        std::cout<<"BACKEND "<<nnue::name(mode)<<"\n";
        bench("update",100000,[&](int i){size_t k=i%(b.size()-1);return n.update(a[k],b[k],b[k+1]).a[i%2][i%H];});
        bench("init",10000,[&](int i){return n.init(b[i%b.size()]).a[i%2][i%H];});
        bench("eval",20000,[&](int i){size_t k=i%b.size();return n.eval(b[k],a[k]);});
        bench("policy",10000,[&](int i){size_t k=i%b.size();return n.policy(b[k],a[k],true)[(i*13)%P];});
        Limits l;l.ms=30000;l.depth=8;l.nodes=5000;
        const auto start=std::chrono::steady_clock::now();
        uint64_t nodes=0;int sum=0;
        for(int i:{32,68,125}){
            Search s(n,l);auto x=s.run(all[i]);nodes+=x.nodes;sum+=x.move+1000*x.score;
        }
        const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        std::cout<<"search "<<nodes<<" nodes "<<seconds<<" s "<<nodes/seconds<<" NPS checksum "<<sum<<"\n";
    }
}
}

int main(int argc,char** argv) {
    try {
        auto net=std::make_unique<Net>();
        auto boards=positions();
        synthetic(*net);parity(*net,boards);
        synthetic(*net,true);parity(*net,boards);
        synthetic(*net,true,true);parity(*net,boards);
        if(argc>1) {
            net->load(argv[1]);parity(*net,boards);
            if(argc>2&&std::string(argv[2])=="--bench")benchmark(*net,boards);
        }
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<"FAIL "<<e.what()<<"\n";return 1;
    }
}
