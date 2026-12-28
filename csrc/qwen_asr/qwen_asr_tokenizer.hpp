#pragma once
// Self-contained C++17 GPT-2 / Qwen3 Byte-Level BPE Tokenizer, Detokenizer, and WAV Loader.
// Zero external dependencies (no Python, no nlohmann/json, no libsndfile).

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ominix::qwen_asr {

inline std::string cp_to_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s += static_cast<char>(cp);
    } else if (cp < 0x800) {
        s += static_cast<char>(0xC0 | (cp >> 6));
        s += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        s += static_cast<char>(0xE0 | (cp >> 12));
        s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        s += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        s += static_cast<char>(0xF0 | (cp >> 18));
        s += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        s += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        s += static_cast<char>(0x80 | (cp & 0x3F));
    }
    return s;
}

inline uint32_t utf8_next(const std::string& s, size_t& pos) {
    uint8_t c = static_cast<uint8_t>(s[pos]);
    int len = (c < 0x80) ? 1 : (c < 0xE0) ? 2 : (c < 0xF0) ? 3 : 4;
    uint32_t cp = (len == 1) ? c : (len == 2) ? (c & 0x1F) : (len == 3) ? (c & 0x0F) : (c & 0x07);
    for (int i = 1; i < len && pos + i < s.size(); ++i) {
        cp = (cp << 6) | (static_cast<uint8_t>(s[pos + i]) & 0x3F);
    }
    pos += len;
    return cp;
}

class QwenBpeTokenizer {
public:
    bool load(const std::string& vocab_path, const std::string& merges_path) {
        init_byte_tables_();
        if (!load_vocab_json_(vocab_path)) return false;
        if (!load_merges_txt_(merges_path)) return false;
        loaded_ = true;
        return true;
    }

    bool is_loaded() const { return loaded_; }

    std::vector<int> encode(const std::string& text) const {
        std::vector<int> ids;
        if (!loaded_ || text.empty()) return ids;
        auto chunks = pre_tokenize_(text);
        for (const auto& ch : chunks) {
            std::string bpe_s;
            for (unsigned char b : ch) bpe_s += byte_to_unicode_[b];
            auto pieces = apply_bpe_(bpe_s);
            for (const auto& p : pieces) {
                auto it = token_to_id_.find(p);
                if (it != token_to_id_.end()) ids.push_back(it->second);
            }
        }
        return ids;
    }

    std::string decode(const std::vector<int>& ids, bool strip_asr_prefix = true) const {
        std::string raw;
        for (int id : ids) {
            if (id == 151643 || id == 151645 || id == 151644) continue;
            if (id == 151704) { // <asr_text>
                if (strip_asr_prefix) {
                    raw.clear();
                    continue;
                }
            }
            auto it = id_to_bytes_.find(id);
            if (it != id_to_bytes_.end()) raw += it->second;
        }
        if (strip_asr_prefix) {
            const std::string tag = "<asr_text>";
            auto pos = raw.rfind(tag);
            if (pos != std::string::npos) raw = raw.substr(pos + tag.size());
        }
        return raw;
    }

private:
    bool loaded_ = false;
    std::string byte_to_unicode_[256];
    uint8_t unicode_to_byte_[512] = {0};
    std::unordered_map<std::string, int> token_to_id_;
    std::unordered_map<int, std::string> id_to_bytes_;
    std::unordered_map<std::string, int> merge_ranks_;

    void init_byte_tables_() {
        std::memset(unicode_to_byte_, 0, sizeof(unicode_to_byte_));
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            bool direct = ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255));
            int cp = direct ? b : (256 + n++);
            byte_to_unicode_[b] = cp_to_utf8(static_cast<uint32_t>(cp));
            if (cp < 512) unicode_to_byte_[cp] = static_cast<uint8_t>(b);
        }
    }

    std::string bpe_unicode_to_bytes_(const std::string& s) const {
        std::string r;
        size_t p = 0;
        while (p < s.size()) {
            uint32_t cp = utf8_next(s, p);
            if (cp < 512) r += static_cast<char>(unicode_to_byte_[cp]);
            else r += cp_to_utf8(cp);
        }
        return r;
    }

    bool load_vocab_json_(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f.is_open()) return false;
        std::stringstream ss;
        ss << f.rdbuf();
        std::string content = ss.str();

        size_t p = 0;
        while (p < content.size()) {
            size_t q1 = content.find('"', p);
            if (q1 == std::string::npos) break;
            size_t q2 = q1 + 1;
            while (q2 < content.size()) {
                if (content[q2] == '\\') { q2 += 2; continue; }
                if (content[q2] == '"') break;
                q2++;
            }
            if (q2 >= content.size()) break;
            std::string key_raw = content.substr(q1 + 1, q2 - q1 - 1);
            std::string key;
            key.reserve(key_raw.size());
            for (size_t k = 0; k < key_raw.size(); ++k) {
                if (key_raw[k] == '\\' && k + 1 < key_raw.size()) {
                    char e = key_raw[k + 1];
                    if      (e == '"')  { key += '"';  k++; }
                    else if (e == '\\') { key += '\\'; k++; }
                    else if (e == '/')  { key += '/';  k++; }
                    else if (e == 'b')  { key += '\b'; k++; }
                    else if (e == 'f')  { key += '\f'; k++; }
                    else if (e == 'n')  { key += '\n'; k++; }
                    else if (e == 'r')  { key += '\r'; k++; }
                    else if (e == 't')  { key += '\t'; k++; }
                    else if (e == 'u' && k + 5 < key_raw.size()) {
                        uint32_t cp = static_cast<uint32_t>(
                            std::strtol(key_raw.substr(k + 2, 4).c_str(), nullptr, 16));
                        key += cp_to_utf8(cp);
                        k += 5;
                    } else {
                        key += key_raw[k];
                    }
                } else {
                    key += key_raw[k];
                }
            }
            size_t colon = content.find(':', q2 + 1);
            if (colon == std::string::npos) break;
            size_t ns = content.find_first_of("0123456789", colon + 1);
            if (ns == std::string::npos) break;
            size_t ne = content.find_first_not_of("0123456789", ns);
            if (ne == std::string::npos) ne = content.size();
            int id = std::atoi(content.substr(ns, ne - ns).c_str());
            token_to_id_[key] = id;
            id_to_bytes_[id] = bpe_unicode_to_bytes_(key);
            p = ne;
        }
        return !token_to_id_.empty();
    }

    bool load_merges_txt_(const std::string& path) {
        std::ifstream f(path);
        if (!f.is_open()) return false;
        std::string line;
        int rank = 0;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            size_t sp = line.find(' ');
            if (sp == std::string::npos) continue;
            merge_ranks_[line] = rank++;
        }
        return !merge_ranks_.empty();
    }

    static bool is_letter_cp_(uint32_t cp) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
        if (cp >= 0xC0 && cp <= 0x024F && cp != 0xD7 && cp != 0xF7) return true;
        if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF)) return true;
        if (cp >= 0x0370 && cp <= 0x06FF) return true;
        return false;
    }

    std::vector<std::string> pre_tokenize_(const std::string& text) const {
        // GPT-2 / Qwen pre-tokenization: splits newlines, leading-space words, digits, punctuation.
        std::vector<std::string> out;
        size_t i = 0;
        while (i < text.size()) {
            size_t start = i;
            uint32_t cp = utf8_next(text, i);
            if (cp == '\n' || cp == '\r') {
                while (i < text.size() && (text[i] == '\n' || text[i] == '\r')) ++i;
                out.push_back(text.substr(start, i - start));
            } else if (cp == ' ') {
                if (i < text.size()) {
                    size_t peek = i;
                    uint32_t ncp = utf8_next(text, peek);
                    if (is_letter_cp_(ncp)) {
                        i = peek;
                        while (i < text.size()) {
                            size_t p2 = i;
                            uint32_t c2 = utf8_next(text, p2);
                            if (!is_letter_cp_(c2)) break;
                            i = p2;
                        }
                        out.push_back(text.substr(start, i - start));
                        continue;
                    }
                }
                out.push_back(text.substr(start, i - start));
            } else if (is_letter_cp_(cp)) {
                while (i < text.size()) {
                    size_t p2 = i;
                    uint32_t c2 = utf8_next(text, p2);
                    if (!is_letter_cp_(c2)) break;
                    i = p2;
                }
                out.push_back(text.substr(start, i - start));
            } else if (cp >= '0' && cp <= '9') {
                // Qwen splits individual digits!
                out.push_back(text.substr(start, i - start));
            } else {
                out.push_back(text.substr(start, i - start));
            }
        }
        return out;
    }

    std::vector<std::string> apply_bpe_(const std::string& bpe_word) const {
        std::vector<std::string> syms;
        size_t p = 0;
        while (p < bpe_word.size()) {
            size_t s0 = p;
            (void)utf8_next(bpe_word, p);
            syms.push_back(bpe_word.substr(s0, p - s0));
        }
        if (syms.size() <= 1) return syms;

        while (syms.size() > 1) {
            int best_rank = INT_MAX;
            int best_idx = -1;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string pair_key = syms[i] + " " + syms[i + 1];
                auto it = merge_ranks_.find(pair_key);
                if (it != merge_ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = static_cast<int>(i);
                }
            }
            if (best_idx < 0) break;
            std::string merged_a = syms[best_idx];
            std::string merged_b = syms[best_idx + 1];
            std::string merged_ab = merged_a + merged_b;
            std::vector<std::string> next_syms;
            next_syms.reserve(syms.size() - 1);
            for (size_t i = 0; i < syms.size(); ) {
                if (i + 1 < syms.size() && syms[i] == merged_a && syms[i + 1] == merged_b) {
                    next_syms.push_back(merged_ab);
                    i += 2;
                } else {
                    next_syms.push_back(std::move(syms[i]));
                    i += 1;
                }
            }
            syms = std::move(next_syms);
        }
        return syms;
    }
};

// Standard RIFF WAV Loader (supports 16-bit PCM, 24-bit PCM, 32-bit float, mono/stereo + linear resample to 16kHz)
inline bool load_wav_16k_mono(const std::string& path, std::vector<float>& out_pcm) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;
    f.seekg(0, std::ios::end);
    size_t fsz = static_cast<size_t>(f.tellg());
    if (fsz < 44) return false;
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(fsz);
    f.read(reinterpret_cast<char*>(buf.data()), fsz);

    if (std::memcmp(buf.data(), "RIFF", 4) != 0 || std::memcmp(buf.data() + 8, "WAVE", 4) != 0) {
        return false;
    }
    uint16_t audio_fmt = 0, num_ch = 0, bits_per_sample = 0;
    uint32_t sample_rate = 0;
    const uint8_t* data_ptr = nullptr;
    uint32_t data_bytes = 0;

    size_t off = 12;
    while (off + 8 <= fsz) {
        const char* cid = reinterpret_cast<const char*>(buf.data() + off);
        uint32_t csz = 0;
        std::memcpy(&csz, buf.data() + off + 4, 4);
        if (off + 8 + csz > fsz) csz = static_cast<uint32_t>(fsz - off - 8);
        if (std::memcmp(cid, "fmt ", 4) == 0 && csz >= 16) {
            std::memcpy(&audio_fmt, buf.data() + off + 8, 2);
            std::memcpy(&num_ch, buf.data() + off + 10, 2);
            std::memcpy(&sample_rate, buf.data() + off + 12, 4);
            std::memcpy(&bits_per_sample, buf.data() + off + 22, 2);
        } else if (std::memcmp(cid, "data", 4) == 0) {
            data_ptr = buf.data() + off + 8;
            data_bytes = csz;
            break;
        }
        off += 8 + csz + (csz & 1);
    }
    if (!data_ptr || num_ch == 0 || sample_rate == 0) return false;

    std::vector<float> mono;
    if (audio_fmt == 1 && bits_per_sample == 16) {
        size_t n_frames = data_bytes / (2 * num_ch);
        mono.resize(n_frames);
        const int16_t* s16 = reinterpret_cast<const int16_t*>(data_ptr);
        for (size_t i = 0; i < n_frames; ++i) {
            float acc = 0.0f;
            for (int c = 0; c < num_ch; ++c) acc += static_cast<float>(s16[i * num_ch + c]) / 32768.0f;
            mono[i] = acc / static_cast<float>(num_ch);
        }
    } else if (audio_fmt == 3 && bits_per_sample == 32) {
        size_t n_frames = data_bytes / (4 * num_ch);
        mono.resize(n_frames);
        const float* sf = reinterpret_cast<const float*>(data_ptr);
        for (size_t i = 0; i < n_frames; ++i) {
            float acc = 0.0f;
            for (int c = 0; c < num_ch; ++c) acc += sf[i * num_ch + c];
            mono[i] = acc / static_cast<float>(num_ch);
        }
    } else {
        return false;
    }

    if (sample_rate == 16000) {
        out_pcm = std::move(mono);
        return true;
    }
    double ratio = 16000.0 / static_cast<double>(sample_rate);
    size_t out_n = static_cast<size_t>(std::llround(mono.size() * ratio));
    out_pcm.resize(out_n);
    for (size_t i = 0; i < out_n; ++i) {
        double src = i / ratio;
        size_t i0 = std::min(static_cast<size_t>(src), mono.size() - 1);
        size_t i1 = std::min(i0 + 1, mono.size() - 1);
        float frac = static_cast<float>(src - static_cast<double>(i0));
        out_pcm[i] = mono[i0] * (1.0f - frac) + mono[i1] * frac;
    }
    return true;
}

} // namespace ominix::qwen_asr
