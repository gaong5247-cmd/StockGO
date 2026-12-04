#pragma once
#include "board.hpp"
#include <array>
#include <cstdint>

namespace sg {
inline constexpr int RelPerSide=6, RelPerPoint=12, RelFeatures=P*RelPerPoint;

// Perspective-neutral local flags. Low six bits are black, high six white.
// Each group: empty adjacent, empty >=2 adjacent stones, adjacent atari,
// adjacent 2-liberty stone, occupied same-color contact, occupied enemy contact.
// ">=2" counts stones, not distinct chains. No claim of ladder/ko legality.
inline uint16_t local_flags(const Board& b,int p){
    if(!b.on(p))return 0;
    // Packed 3-bit counters avoid six per-neighbor branches. At most four
    // neighbors, so counters cannot carry into adjacent fields.
    constexpr std::array<unsigned,9> contributions{
        0, 1|(1u<<6), 1|(1u<<12), 1, 1,
        (1u<<3)|(1u<<9), (1u<<3)|(1u<<15), 1u<<3, 1u<<3
    };
    unsigned sum=0;
    b.neighbors(p,[&](int q){sum+=contributions[b.feature[q]];});
    const int black=sum&7,white=(sum>>3)&7;
    const int c=b.stones[p];
    uint16_t m=0;
    if(!c){
        m=uint16_t((black?1:0)|(black>=2?2:0)|((sum>>6)&7?4:0)|((sum>>12)&7?8:0));
        m|=uint16_t(((white?1:0)|(white>=2?2:0)|((sum>>9)&7?4:0)|((sum>>15)&7?8:0))<<6);
    }else if(c==BLACK)m=uint16_t((black?16:0)|(white?32:0));
    else m=uint16_t(((white?16:0)|(black?32:0))<<6);
    return m;
}
// Additional policy-only features, no extra incremental accumulator state.
// 6 bits per perspective, then 4 neutral geometry/empty-neighbor bits.
// Occupied points have no new flags.
inline constexpr int PatternFeatures=28;
inline uint16_t shape_flags(const Board& b,int p){
    if(!b.on(p)||b.stones[p])return 0;
    int contact[2]{},atari[2]{},healthy[2]{},diag[2]{},diagAtari[2]{},empty=0;
    b.neighbors(p,[&](int q){
        int c=b.stones[q];if(!c){++empty;return;}--c;
        ++contact[c];atari[c]+=b.libs[q]==1;healthy[c]+=b.libs[q]>=3;
    });
    const int x=p%N,y=p/N;
    for(int dy:{-1,1})for(int dx:{-1,1}){
        const int xx=x+dx,yy=y+dy;
        if(xx<0||yy<0||xx>=b.size||yy>=b.size)continue;
        const int q=yy*N+xx,c=b.stones[q];
        if(c){++diag[c-1];diagAtari[c-1]+=b.libs[q]==1;}
    }
    uint16_t result=0;
    for(int side=0;side<2;++side){
        int c=(b.turn-1+side)%2;
        unsigned v=(diag[c]>0?1:0)|(diag[c]>=2?2:0)|(diagAtari[c]>0?4:0)|
                   (atari[c]>=2?8:0)|(healthy[c]>0?16:0)|(diag[c]>0&&contact[c]==0?32:0);
        result|=uint16_t(v<<(side*6));
    }
    unsigned g=(empty>=1?1:0)|(empty>=2?2:0)|(empty>=3?4:0)|
               (x==0||y==0||x==b.size-1||y==b.size-1?8:0);
    return uint16_t(result|(g<<12));
}
}
