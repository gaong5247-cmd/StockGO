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
}
