#include "search.hpp"
#include "tactical_search.hpp"
#include <cctype>
#include <iomanip>
#include <sstream>
#include <string>
using namespace sg;
const std::string cols="ABCDEFGHJKLMNOPQRST";
std::string lower(std::string s){for(char& c:s)c=char(std::tolower(static_cast<unsigned char>(c)));return s;}
int color(std::string s){s=lower(s);if(s=="b"||s=="black")return BLACK;if(s=="w"||s=="white")return WHITE;throw std::runtime_error("invalid color");}
int vertex(std::string s,int size){
    if(lower(s)=="pass")return PASS;
    if(s.size()<2)throw std::runtime_error("invalid vertex");
    auto x=cols.find(char(std::toupper(static_cast<unsigned char>(s[0]))));
    size_t used=0;int y=std::stoi(s.substr(1),&used);
    if(x>=size_t(size)||y<1||y>size||used!=s.size()-1)throw std::runtime_error("invalid vertex");
    return (size-y)*N+int(x);
}
std::string vertex(int p,int size){if(p==PASS)return "pass";return std::string(1,cols[p%N])+std::to_string(size-p/N);}
void require(bool b,const char* msg){if(!b)throw std::runtime_error(msg);}
void selftest(){
    Board b(9,7.5),n;
    auto play=[&](int p,int c){require(b.play(p,c,n),"test illegal");b=n;};
    play(N+1,WHITE);play(1,BLACK);play(N,BLACK);play(N+2,BLACK);
    require(b.libs[N+1]==1,"atari");play(2*N+1,BLACK);
    require(b.stones[N+1]==0,"capture");require(!b.play(N+1,WHITE,n),"suicide");
    Board ko(9,0);
    auto kp=[&](int x,int y,int c){require(ko.play(y*N+x,c,n),"ko setup");ko=n;};
    kp(1,0,BLACK);kp(0,1,BLACK);kp(2,1,BLACK);kp(1,1,WHITE);
    kp(0,2,WHITE);kp(2,2,WHITE);kp(1,3,WHITE);kp(1,2,BLACK);
    require(!ko.play(N+1,WHITE,n),"superko recapture");
    play(PASS,WHITE);play(PASS,BLACK);require(b.passes==2,"pass");
    Net net;net.loaded=true;net.weights.resize(F*H);
    for(size_t i=0;i<net.weights.size();++i)net.weights[i]=int16_t(int(i%17)-8);
    Board a(19,7.5);auto acc=net.init(a);
    for(int i=0;i<30;++i){
        bool found=false;
        for(int p=0;p<P;++p)if(a.play((p*37+i*23)%P,a.turn,n)){found=true;break;}
        require(found,"random legal move");
        acc=net.update(acc,a,n);require(acc.a==net.init(n).a,"incremental mismatch");a=n;
    }
    Net empty;Limits lim;lim.ms=100;lim.depth=3;Search search(empty,lim);
    Board small(9);auto r=search.run(small);require(small.play(r.move,small.turn,n),"search legal");
    std::cout<<"selftest ok\n";
}
int main(int argc,char** argv){
    try{
        Net net;Limits limits;limits.lmr=true;std::string nnueBackend="auto",searchMode="tactical";bool lmrExplicit=false;
        // Named release aliases select a default profile without extra arguments.
        // The explicit --search switch remains authoritative.
        std::string executable=lower(argc>0?argv[0]:"stockgo");
        const auto slash=executable.find_last_of("/\\");
        if(slash!=std::string::npos)executable.erase(0,slash+1);
        const bool namedClassic=executable=="stockgo-classic"||executable=="stockgo-classic.exe"||executable=="stockgo-classic-v3"||executable=="stockgo-classic-v3.exe";
        const bool namedTactical=executable=="stockgo-tactical"||executable=="stockgo-tactical.exe"||executable=="stockgo-tactical-v3"||executable=="stockgo-tactical-v3.exe";
        if(namedClassic)searchMode="classic";
        const bool namedProfile=namedClassic||namedTactical;
        for(int i=1;i<argc;++i){
            std::string arg=argv[i];
            if(arg=="--selftest"){selftest();return 0;}
            if(arg=="--lmr"){limits.lmr=true;lmrExplicit=true;continue;}
            if(arg=="--no-lmr"){limits.lmr=false;lmrExplicit=true;continue;}
            if(arg=="--no-extensions"){limits.extensions=false;continue;}
            if(arg=="--help"){std::cout<<"StockGO --net FILE --time-ms N --depth N --nodes N --root-width N --width N [--search classic|tactical] [--lmr|--no-lmr] [--qdepth 0..2] [--qwidth N] [--no-extensions] [--nnue-backend auto|scalar|avx2]\n";return 0;}
            if(i+1>=argc)throw std::runtime_error("missing option value");
            std::string v=argv[++i];
            if(arg=="--net")net.load(v);
            else if(arg=="--nnue-backend")nnueBackend=v;
            else if(arg=="--search"){if(v!="classic"&&v!="tactical")throw std::runtime_error("search must be classic or tactical");searchMode=v;}
            else if(arg=="--qdepth")limits.qdepth=std::clamp(std::stoi(v),0,2);
            else if(arg=="--qwidth")limits.qwidth=std::clamp(std::stoi(v),1,16);
            else if(arg=="--time-ms")limits.ms=std::clamp(std::stoi(v),1,600000);
            else if(arg=="--depth")limits.depth=std::clamp(std::stoi(v),1,20);
            else if(arg=="--nodes")limits.nodes=std::clamp<uint64_t>(std::stoull(v),1,1000000000);
            else if(arg=="--root-width")limits.rootWidth=std::clamp(std::stoi(v),1,P);
            else if(arg=="--width")limits.width=std::clamp(std::stoi(v),1,P);
            else throw std::runtime_error("unknown option "+arg);
        }
        if(searchMode=="classic"&&!lmrExplicit)limits.lmr=false;
        net.backend=nnue::choose_backend(nnueBackend);
        std::cerr<<"StockGO 0.1.4 | "<<(net.loaded?"NNUE loaded (19x19)":"heuristic baseline; no trained network")<<" | backend "<<nnue::name(net.backend)<<" | search "<<searchMode<<"\n";
        Board b;std::vector<Board> undo;std::array<int,3> clocks{};
        const std::string commands="protocol_version name version known_command list_commands quit boardsize clear_board komi play genmove undo showboard final_score time_settings time_left stockgo_eval stockgo_time stockgo_nnue_backend stockgo_net_format stockgo_local_features stockgo_search_mode stockgo_policy";
        std::string line;
        while(std::getline(std::cin,line)){
            auto comment=line.find('#');if(comment!=std::string::npos)line.resize(comment);
            std::istringstream in(line);std::string cmd,id,reply;bool ok=true,quit=false;
            if(!(in>>cmd))continue;
            if(std::all_of(cmd.begin(),cmd.end(),[](unsigned char c){return std::isdigit(c);})){id=cmd;if(!(in>>cmd))cmd="";}
            try{
                auto word=[&](){std::string s;if(!(in>>s))throw std::runtime_error("missing argument");return s;};
                auto known=[&](const std::string& c){return (" "+commands+" ").find(" "+c+" ")!=std::string::npos;};
                if(cmd=="protocol_version")reply="2";
                else if(cmd=="name")reply=namedProfile?(searchMode=="classic"?"StockGO Classic":"StockGO Tactical"):"StockGO";
                else if(cmd=="version")reply="0.1.4";
                else if(cmd=="list_commands"){reply=commands;std::replace(reply.begin(),reply.end(),' ','\n');}
                else if(cmd=="known_command")reply=known(word())?"true":"false";
                else if(cmd=="quit")quit=true;
                else if(cmd=="boardsize"){int n=std::stoi(word());require(n>=2&&n<=19,"unacceptable size");b=Board(n,b.komi);undo.clear();}
                else if(cmd=="clear_board"){b=Board(b.size,b.komi);undo.clear();clocks={};}
                else if(cmd=="komi"){double k=std::stod(word());require(std::isfinite(k)&&std::abs(k)<=1000,"invalid komi");b.komi=k;for(auto& u:undo)u.komi=k;}
                else if(cmd=="play"){
                    int c=color(word()),p=vertex(word(),b.size);Board next;
                    require(b.play(p,c,next),"illegal move");undo.push_back(b);b=std::move(next);
                }else if(cmd=="genmove"){
                    int c=color(word());Board root=b;root.turn=c;Limits l=limits;
                    if(clocks[c]>0)l.ms=std::min(l.ms,clocks[c]);
                    Result r;if(searchMode=="classic"){Search s(net,l);r=s.run(root);}else{TacticalSearch s(net,l);r=s.run(root);}Board next;
                    require(b.play(r.move,c,next),"search returned illegal move");undo.push_back(b);b=std::move(next);
                    reply=vertex(r.move,b.size);std::cerr<<"depth "<<r.depth<<" nodes "<<r.nodes<<" score "<<r.score<<" move "<<reply<<" qnodes "<<r.qnodes<<" cuts "<<r.cutoffs<<" lmr "<<r.reductions<<" re "<<r.researches<<" ext "<<r.extensions<<"\n";
                }else if(cmd=="undo"){require(!undo.empty(),"cannot undo");b=undo.back();undo.pop_back();}
                else if(cmd=="time_settings"){
                    int main=std::stoi(word()),byo=std::stoi(word()),stones=std::stoi(word());
                    require(main>=0&&byo>=0&&stones>=0,"invalid time");
                    int per=byo>0?std::max(1,byo*1000/std::max(1,stones)):std::max(1,main*1000/40);
                    clocks[BLACK]=clocks[WHITE]=per;
                }else if(cmd=="time_left"){
                    int c=color(word()),t=std::stoi(word()),stones=std::stoi(word());require(t>=0&&stones>=0,"invalid time");
                    clocks[c]=std::max(1,t*1000/std::max(1,stones?stones:30));
                }else if(cmd=="stockgo_time")limits.ms=std::clamp(std::stoi(word()),1,600000);
                else if(cmd=="stockgo_search_mode")reply=searchMode;
                else if(cmd=="stockgo_nnue_backend")reply=nnue::name(net.backend);
                else if(cmd=="stockgo_net_format")reply=net.loaded?(net.expressive?"SGNNUE03":net.relational?"SGNNUE02":"SGNNUE01"):"none";
                else if(cmd=="stockgo_local_features"){
                    std::ostringstream o;for(int p=0;p<P;++p){if(p)o<<' ';o<<local_flags(b,p);}reply=o.str();
                }
                else if(cmd=="stockgo_policy"){
                    auto policy=net.policy(b,net.init(b));std::ostringstream o;o<<std::setprecision(9);
                    for(int p=0;p<=P;++p){if(p)o<<' ';o<<policy[p];}reply=o.str();
                }
                else if(cmd=="stockgo_eval")reply=std::to_string(net.eval(b,net.init(b)));
                else if(cmd=="final_score"){
                    double v=b.areaScore();std::ostringstream o;
                    if(std::abs(v)<1e-8)o<<"0";else o<<(v>0?"B+":"W+")<<std::abs(v);reply=o.str();
                }else if(cmd=="showboard"){
                    std::ostringstream o;o<<"\n";
                    for(int y=0;y<b.size;++y){o<<std::setw(2)<<b.size-y<<" ";for(int x=0;x<b.size;++x){auto c=b.stones[y*N+x];o<<(c==BLACK?'X':c==WHITE?'O':'.')<<' ';}o<<"\n";}
                    o<<"   ";for(int x=0;x<b.size;++x)o<<cols[x]<<' ';reply=o.str();
                }else throw std::runtime_error("unknown command");
            }catch(const std::exception& e){ok=false;reply=e.what();}
            std::cout<<(ok?'=':'?')<<id<<(reply.empty()?"":" ")<<reply<<"\n\n"<<std::flush;
            if(quit)return 0;
        }
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
