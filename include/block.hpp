#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

struct Block {
    std::uint32_t loc; //[0, capacity)
    std::uint32_t used_tokens;
};

struct BlockManager {
    public:
        inline static std::uint32_t BlockSize {0};
        inline static std::uint32_t Capacity {0};
        inline static std::uint32_t sumblocks {0};
        std::uint32_t append() { // 1
            if(!blocks.size()){
                blocks.push_back(CallBlock());
                sumblocks++;
                blocks.back().used_tokens++;
                return 1;
            }
            if(blocks.back().used_tokens < BlockSize) {
                blocks.back().used_tokens++;
                return 0;
            }
            else {
                blocks.push_back(CallBlock());
                sumblocks++;
                blocks.back().used_tokens++;
                return 1;
            }
        }

        std::uint32_t append(std::uint32_t t) {
            if(!blocks.size() && t) {
                blocks.push_back(CallBlock());
                sumblocks++;
            }
            std::uint32_t s = 0;
            while(t) {
                std::uint32_t r = BlockSize - blocks.back().used_tokens;
                r = std::min(r, t);
                blocks.back().used_tokens += r;
                t -= r;
                if(t) blocks.push_back(CallBlock()), s++, sumblocks++;
            }
            return s;
        }

        std::uint32_t NumBlock(){
            return blocks.size();
        }

        static std::uint32_t CalcBlocks(std::uint32_t n) {
            return n / BlockSize + (n % BlockSize != 0);
        }

        void release() {
            for(auto [x, z] : blocks)
                delloc.push_back(x), sumblocks--;
            blocks.clear();
        }

        static void init(std::uint32_t sz, std::uint32_t cty) {
            BlockSize = sz;
            Capacity = cty;
            total = sumblocks = 0;
            delloc.clear();
        }
    private:
        inline static std::uint32_t total {0};
        inline static std::vector<uint32_t> delloc;

        std::vector<Block> blocks;


        Block CallBlock() {
            if(delloc.size()) {
                Block res = {delloc.back(), 0};
                delloc.pop_back();
                return res;
            }
            // assert(Total <= Capacity);
            return Block{total++, 0};
        }
};
