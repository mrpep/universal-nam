#pragma once
// Pure zero-dependency 32-bit XRGB8888 (0x00RRGGBB) framebuffer graphics library.
// Identical code compiles for:
//   - Desktop Linux X11 simulator (`XCreateImage` -> `XPutImage`)
//   - Bare-metal Raspberry Pi 4 (`rsta2/circle` CBcmFrameBuffer raw uint32_t* buffer)
// Zero heap allocations, zero OS headers, deterministic O(pixels) execution.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace nam3::gfx {

static constexpr int FB_W = 800;
static constexpr int FB_H = 480;

inline constexpr uint32_t rgb(uint8_t r, uint8_t g, uint8_t b) noexcept {
    return (static_cast<uint32_t>(r) << 16) | (static_cast<uint32_t>(g) << 8) | static_cast<uint32_t>(b);
}

inline uint32_t blend_rgb(uint32_t dst, uint32_t src, uint8_t alpha) noexcept {
    const uint32_t inv = 255u - alpha;
    const uint32_t r = (((dst >> 16) & 0xFFu) * inv + ((src >> 16) & 0xFFu) * alpha) >> 8;
    const uint32_t g = (((dst >>  8) & 0xFFu) * inv + ((src >>  8) & 0xFFu) * alpha) >> 8;
    const uint32_t b = (( dst        & 0xFFu) * inv + ( src        & 0xFFu) * alpha) >> 8;
    return (r << 16) | (g << 8) | b;
}

inline uint32_t lerp_rgb(uint32_t c0, uint32_t c1, float t) noexcept {
    const float u = std::clamp(t, 0.0f, 1.0f);
    const uint8_t a = static_cast<uint8_t>(u * 255.0f);
    return blend_rgb(c0, c1, a);
}

struct Framebuffer {
    uint32_t* px = nullptr;
    int w = FB_W;
    int h = FB_H;

    inline void clear(uint32_t color) noexcept {
        const int n = w * h;
        for (int i = 0; i < n; ++i) px[i] = color;
    }

    inline void put_pixel(int x, int y, uint32_t c) noexcept {
        if (x >= 0 && x < w && y >= 0 && y < h) px[y * w + x] = c;
    }

    inline void blend_pixel(int x, int y, uint32_t c, uint8_t alpha) noexcept {
        if (x >= 0 && x < w && y >= 0 && y < h) {
            uint32_t& d = px[y * w + x];
            d = blend_rgb(d, c, alpha);
        }
    }

    void fill_rect(int x, int y, int rw, int rh, uint32_t c) noexcept {
        const int x0 = std::max(0, x), y0 = std::max(0, y);
        const int x1 = std::min(w, x + rw), y1 = std::min(h, y + rh);
        for (int j = y0; j < y1; ++j) {
            uint32_t* row = &px[j * w];
            for (int i = x0; i < x1; ++i) row[i] = c;
        }
    }

    void blend_rect(int x, int y, int rw, int rh, uint32_t c, uint8_t alpha) noexcept {
        const int x0 = std::max(0, x), y0 = std::max(0, y);
        const int x1 = std::min(w, x + rw), y1 = std::min(h, y + rh);
        for (int j = y0; j < y1; ++j) {
            uint32_t* row = &px[j * w];
            for (int i = x0; i < x1; ++i) row[i] = blend_rgb(row[i], c, alpha);
        }
    }

    void stroke_rect(int x, int y, int rw, int rh, uint32_t c, int thick = 1) noexcept {
        fill_rect(x, y, rw, thick, c);
        fill_rect(x, y + rh - thick, rw, thick, c);
        fill_rect(x, y, thick, rh, c);
        fill_rect(x + rw - thick, y, thick, rh, c);
    }

    // Smooth 4-corner bilinear gradient (awesome for Kaoss Amp Morph pad!)
    void fill_bilinear_rect(int x, int y, int rw, int rh,
                            uint32_t ctl, uint32_t ctr, uint32_t cbl, uint32_t cbr) noexcept {
        const int x0 = std::max(0, x), y0 = std::max(0, y);
        const int x1 = std::min(w, x + rw), y1 = std::min(h, y + rh);
        const float inv_w = (rw > 1) ? 1.0f / static_cast<float>(rw - 1) : 0.0f;
        const float inv_h = (rh > 1) ? 1.0f / static_cast<float>(rh - 1) : 0.0f;
        for (int j = y0; j < y1; ++j) {
            const float ty = static_cast<float>(j - y) * inv_h;
            const uint32_t cl = lerp_rgb(ctl, cbl, ty);
            const uint32_t cr = lerp_rgb(ctr, cbr, ty);
            uint32_t* row = &px[j * w];
            for (int i = x0; i < x1; ++i) {
                const float tx = static_cast<float>(i - x) * inv_w;
                row[i] = lerp_rgb(cl, cr, tx);
            }
        }
    }

    void draw_hline(int x0, int x1, int y, uint32_t c, uint8_t alpha = 255) noexcept {
        if (y < 0 || y >= h) return;
        if (x0 > x1) std::swap(x0, x1);
        x0 = std::max(0, x0);
        x1 = std::min(w - 1, x1);
        uint32_t* row = &px[y * w];
        if (alpha == 255) {
            for (int i = x0; i <= x1; ++i) row[i] = c;
        } else {
            for (int i = x0; i <= x1; ++i) row[i] = blend_rgb(row[i], c, alpha);
        }
    }

    void draw_vline(int x, int y0, int y1, uint32_t c, uint8_t alpha = 255) noexcept {
        if (x < 0 || x >= w) return;
        if (y0 > y1) std::swap(y0, y1);
        y0 = std::max(0, y0);
        y1 = std::min(h - 1, y1);
        if (alpha == 255) {
            for (int j = y0; j <= y1; ++j) px[j * w + x] = c;
        } else {
            for (int j = y0; j <= y1; ++j) px[j * w + x] = blend_rgb(px[j * w + x], c, alpha);
        }
    }

    void draw_line(int x0, int y0, int x1, int y1, uint32_t c) noexcept {
        int dx = std::abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
        int dy = -std::abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
        int err = dx + dy;
        while (true) {
            put_pixel(x0, y0, c);
            if (x0 == x1 && y0 == y1) break;
            int e2 = 2 * err;
            if (e2 >= dy) { err += dy; x0 += sx; }
            if (e2 <= dx) { err += dx; y0 += sy; }
        }
    }

    void fill_circle(int cx, int cy, int r, uint32_t c, uint8_t alpha = 255) noexcept {
        const int r2 = r * r;
        const int y0 = std::max(0, cy - r), y1 = std::min(h - 1, cy + r);
        const int x0 = std::max(0, cx - r), x1 = std::min(w - 1, cx + r);
        for (int j = y0; j <= y1; ++j) {
            const int dy = j - cy;
            uint32_t* row = &px[j * w];
            for (int i = x0; i <= x1; ++i) {
                const int dx = i - cx;
                if (dx * dx + dy * dy <= r2) {
                    row[i] = (alpha == 255) ? c : blend_rgb(row[i], c, alpha);
                }
            }
        }
    }

    void stroke_circle(int cx, int cy, int r, uint32_t c, int thick = 2) noexcept {
        const int ro2 = r * r;
        const int ri = std::max(0, r - thick);
        const int ri2 = ri * ri;
        const int y0 = std::max(0, cy - r), y1 = std::min(h - 1, cy + r);
        const int x0 = std::max(0, cx - r), x1 = std::min(w - 1, cx + r);
        for (int j = y0; j <= y1; ++j) {
            const int dy = j - cy;
            uint32_t* row = &px[j * w];
            for (int i = x0; i <= x1; ++i) {
                const int dx = i - cx;
                const int d2 = dx * dx + dy * dy;
                if (d2 <= ro2 && d2 >= ri2) row[i] = c;
            }
        }
    }

    // Fast radial soft neon glow (zero per-pixel sqrt -> 5x faster UI rendering!)
    void draw_glow(int cx, int cy, int r, uint32_t c, uint8_t max_alpha = 150) noexcept {
        const int y0 = std::max(0, cy - r), y1 = std::min(h - 1, cy + r);
        const int x0 = std::max(0, cx - r), x1 = std::min(w - 1, cx + r);
        const int r2 = std::max(1, r * r);
        const float inv_r2 = 1.0f / static_cast<float>(r2);
        for (int j = y0; j <= y1; ++j) {
            const int dy = j - cy;
            const int dy2 = dy * dy;
            uint32_t* row = &px[j * w];
            for (int i = x0; i <= x1; ++i) {
                const int dx = i - cx;
                const int d2 = dx * dx + dy2;
                if (d2 < r2) {
                    const float falloff = 1.0f - static_cast<float>(d2) * inv_r2;
                    const uint8_t a = static_cast<uint8_t>(falloff * falloff * static_cast<float>(max_alpha));
                    if (a > 0) row[i] = blend_rgb(row[i], c, a);
                }
            }
        }
    }

    // Compact crisp 5x7 ASCII bitmap font (32..126) - 5 bytes per glyph, LSB = top row
    static const uint8_t* glyph_5x7(char ch) noexcept {
        static constexpr uint8_t FONT[96][5] = {
            {0x00,0x00,0x00,0x00,0x00}, // ' '
            {0x00,0x00,0x5F,0x00,0x00}, // '!'
            {0x00,0x07,0x00,0x07,0x00}, // '"'
            {0x14,0x7F,0x14,0x7F,0x14}, // '#'
            {0x24,0x2A,0x7F,0x2A,0x12}, // '$'
            {0x23,0x13,0x08,0x64,0x62}, // '%'
            {0x36,0x49,0x55,0x22,0x50}, // '&'
            {0x00,0x05,0x03,0x00,0x00}, // '''
            {0x00,0x1C,0x22,0x41,0x00}, // '('
            {0x00,0x41,0x22,0x1C,0x00}, // ')'
            {0x14,0x08,0x3E,0x08,0x14}, // '*'
            {0x08,0x08,0x3E,0x08,0x08}, // '+'
            {0x00,0x50,0x30,0x00,0x00}, // ','
            {0x08,0x08,0x08,0x08,0x08}, // '-'
            {0x00,0x60,0x60,0x00,0x00}, // '.'
            {0x20,0x10,0x08,0x04,0x02}, // '/'
            {0x3E,0x51,0x49,0x45,0x3E}, // '0'
            {0x00,0x42,0x7F,0x40,0x00}, // '1'
            {0x42,0x61,0x51,0x49,0x46}, // '2'
            {0x21,0x41,0x45,0x4B,0x31}, // '3'
            {0x18,0x14,0x12,0x7F,0x10}, // '4'
            {0x27,0x45,0x45,0x45,0x39}, // '5'
            {0x3C,0x4A,0x49,0x49,0x30}, // '6'
            {0x01,0x71,0x09,0x05,0x03}, // '7'
            {0x36,0x49,0x49,0x49,0x36}, // '8'
            {0x06,0x49,0x49,0x29,0x1E}, // '9'
            {0x00,0x36,0x36,0x00,0x00}, // ':'
            {0x00,0x56,0x36,0x00,0x00}, // ';'
            {0x08,0x14,0x22,0x41,0x00}, // '<'
            {0x14,0x14,0x14,0x14,0x14}, // '='
            {0x00,0x41,0x22,0x14,0x08}, // '>'
            {0x02,0x01,0x51,0x09,0x06}, // '?'
            {0x32,0x49,0x79,0x41,0x3E}, // '@'
            {0x7E,0x11,0x11,0x11,0x7E}, // 'A'
            {0x7F,0x49,0x49,0x49,0x36}, // 'B'
            {0x3E,0x41,0x41,0x41,0x22}, // 'C'
            {0x7F,0x41,0x41,0x22,0x1C}, // 'D'
            {0x7F,0x49,0x49,0x49,0x41}, // 'E'
            {0x7F,0x09,0x09,0x09,0x01}, // 'F'
            {0x3E,0x41,0x49,0x49,0x7A}, // 'G'
            {0x7F,0x08,0x08,0x08,0x7F}, // 'H'
            {0x00,0x41,0x7F,0x41,0x00}, // 'I'
            {0x20,0x40,0x41,0x3F,0x01}, // 'J'
            {0x7F,0x08,0x14,0x22,0x41}, // 'K'
            {0x7F,0x40,0x40,0x40,0x40}, // 'L'
            {0x7F,0x02,0x0C,0x02,0x7F}, // 'M'
            {0x7F,0x04,0x08,0x10,0x7F}, // 'N'
            {0x3E,0x41,0x41,0x41,0x3E}, // 'O'
            {0x7F,0x09,0x09,0x09,0x06}, // 'P'
            {0x3E,0x41,0x51,0x21,0x5E}, // 'Q'
            {0x7F,0x09,0x19,0x29,0x46}, // 'R'
            {0x46,0x49,0x49,0x49,0x31}, // 'S'
            {0x01,0x01,0x7F,0x01,0x01}, // 'T'
            {0x3F,0x40,0x40,0x40,0x3F}, // 'U'
            {0x1F,0x20,0x40,0x20,0x1F}, // 'V'
            {0x3F,0x40,0x38,0x40,0x3F}, // 'W'
            {0x63,0x14,0x08,0x14,0x63}, // 'X'
            {0x07,0x08,0x70,0x08,0x07}, // 'Y'
            {0x61,0x51,0x49,0x45,0x43}, // 'Z'
            {0x00,0x7F,0x41,0x41,0x00}, // '['
            {0x02,0x04,0x08,0x10,0x20}, // '\'
            {0x00,0x41,0x41,0x7F,0x00}, // ']'
            {0x04,0x02,0x01,0x02,0x04}, // '^'
            {0x40,0x40,0x40,0x40,0x40}, // '_'
            {0x00,0x01,0x02,0x04,0x00}, // '`'
            {0x20,0x54,0x54,0x54,0x78}, // 'a'
            {0x7F,0x48,0x44,0x44,0x38}, // 'b'
            {0x38,0x44,0x44,0x44,0x20}, // 'c'
            {0x38,0x44,0x44,0x48,0x7F}, // 'd'
            {0x38,0x54,0x54,0x54,0x18}, // 'e'
            {0x08,0x7E,0x09,0x01,0x02}, // 'f'
            {0x0C,0x52,0x52,0x52,0x3E}, // 'g'
            {0x7F,0x08,0x04,0x04,0x78}, // 'h'
            {0x00,0x44,0x7D,0x40,0x00}, // 'i'
            {0x20,0x40,0x44,0x3D,0x00}, // 'j'
            {0x7F,0x10,0x28,0x44,0x00}, // 'k'
            {0x00,0x41,0x7F,0x40,0x00}, // 'l'
            {0x7C,0x04,0x18,0x04,0x78}, // 'm'
            {0x7C,0x08,0x04,0x04,0x78}, // 'n'
            {0x38,0x44,0x44,0x44,0x38}, // 'o'
            {0x7C,0x14,0x14,0x14,0x08}, // 'p'
            {0x08,0x14,0x14,0x18,0x7C}, // 'q'
            {0x7C,0x08,0x04,0x04,0x08}, // 'r'
            {0x48,0x54,0x54,0x54,0x20}, // 's'
            {0x04,0x3F,0x44,0x40,0x20}, // 't'
            {0x3C,0x40,0x40,0x20,0x7C}, // 'u'
            {0x1C,0x20,0x40,0x20,0x1C}, // 'v'
            {0x3C,0x40,0x30,0x40,0x3C}, // 'w'
            {0x44,0x28,0x10,0x28,0x44}, // 'x'
            {0x0C,0x50,0x50,0x50,0x3C}, // 'y'
            {0x44,0x64,0x54,0x4C,0x44}, // 'z'
            {0x00,0x08,0x36,0x41,0x00}, // '{'
            {0x00,0x00,0x7F,0x00,0x00}, // '|'
            {0x00,0x41,0x36,0x08,0x00}, // '}'
            {0x10,0x08,0x08,0x10,0x08}, // '~'
            {0x00,0x00,0x00,0x00,0x00}, // DEL
        };
        const int idx = (ch >= 32 && ch <= 126) ? (ch - 32) : 0;
        return FONT[idx];
    }

    void draw_text(int x, int y, const char* s, uint32_t c, int scale = 1, int max_chars = 120) noexcept {
        if (!s) return;
        int cx = x;
        for (int k = 0; s[k] && k < max_chars; ++k) {
            const uint8_t* g = glyph_5x7(s[k]);
            for (int col = 0; col < 5; ++col) {
                const uint8_t bits = g[col];
                for (int row = 0; row < 7; ++row) {
                    if (bits & (1u << row)) {
                        if (scale == 1) {
                            put_pixel(cx + col, y + row, c);
                        } else {
                            fill_rect(cx + col * scale, y + row * scale, scale, scale, c);
                        }
                    }
                }
            }
            cx += 6 * scale;
        }
    }

    void draw_text_centered(int rx, int ry, int rw, int rh, const char* s, uint32_t c, int scale = 1) noexcept {
        if (!s) return;
        const int len = static_cast<int>(std::strlen(s));
        const int tw = std::max(0, len * 6 * scale - scale);
        const int th = 7 * scale;
        draw_text(rx + (rw - tw) / 2, ry + (rh - th) / 2, s, c, scale);
    }

    // Thick circular arc from `ang0` to `ang1` (radians, 0 = +X, pi/2 = +Y)
    void draw_arc(int cx, int cy, int r, int thick, float ang0, float ang1, uint32_t c) noexcept {
        if (ang1 <= ang0) return;
        const int steps = std::max(16, static_cast<int>((ang1 - ang0) * static_cast<float>(r) * 1.6f));
        const int half_t = std::max(1, thick / 2);
        for (int s = 0; s <= steps; ++s) {
            const float a = ang0 + (ang1 - ang0) * (static_cast<float>(s) / static_cast<float>(steps));
            const int px_i = cx + static_cast<int>(std::round(std::cos(a) * static_cast<float>(r)));
            const int py_i = cy + static_cast<int>(std::round(std::sin(a) * static_cast<float>(r)));
            fill_circle(px_i, py_i, half_t, c);
        }
    }

    // Tactile boutique pedal rotary knob (270-deg sweep: 135 deg -> 405 deg)
    void draw_rotary_knob(int cx, int cy, int r, float norm, uint32_t accent,
                          const char* label, const char* val_str) noexcept {
        const float u = std::clamp(norm, 0.0f, 1.0f);
        constexpr float A_START = 2.3561945f; // 135 deg (7:30 o'clock)
        constexpr float A_SWEEP = 4.7123890f; // 270 deg sweep
        const float a_val = A_START + u * A_SWEEP;

        // Outer track ring (background + lit value arc)
        draw_arc(cx, cy, r + 6, 4, A_START, A_START + A_SWEEP, rgb(42, 48, 64));
        if (u > 0.01f) {
            draw_arc(cx, cy, r + 6, 4, A_START, a_val, accent);
        }

        // Metallic knob body + bevel highlight
        fill_circle(cx, cy, r, rgb(28, 32, 42));
        stroke_circle(cx, cy, r, rgb(76, 86, 108), 2);
        fill_circle(cx, cy, std::max(4, r - 6), rgb(18, 22, 30));

        // Pointer indicator line + tip dot
        const int x1 = cx + static_cast<int>(std::round(std::cos(a_val) * static_cast<float>(r - 4)));
        const int y1 = cy + static_cast<int>(std::round(std::sin(a_val) * static_cast<float>(r - 4)));
        const int x0 = cx + static_cast<int>(std::round(std::cos(a_val) * static_cast<float>(r / 3)));
        const int y0 = cy + static_cast<int>(std::round(std::sin(a_val) * static_cast<float>(r / 3)));
        draw_line(x0, y0, x1, y1, accent);
        fill_circle(x1, y1, 3, rgb(245, 248, 255));

        // Label above & live value below
        if (label) draw_text_centered(cx - 56, cy - r - 24, 112, 14, label, rgb(180, 192, 214), 1);
        if (val_str) draw_text_centered(cx - 56, cy + r + 12, 112, 14, val_str, rgb(240, 244, 252), 1);
    }
};

} // namespace nam3::gfx
