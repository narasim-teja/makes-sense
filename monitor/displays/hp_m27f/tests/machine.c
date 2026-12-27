/* aeon.emulate's machine in C, for tests that run the far image's code by the tens of millions of instructions
   (tests/machine.py decodes the program with aeon.decoder and says what each number here means; tests/test_machine.py holds the
   two machines equal). RAM remembers the width of every store, and a read at another width or place is refused, as
   aeon.harness.Memory does. Time is the instructions run: CYCLES_X10 tenths of a cycle each. */
#include <stdint.h>
#include <string.h>
typedef uint32_t u32;
typedef int32_t s32;
typedef uint8_t u8;
typedef uint64_t u64;

struct ins { u32 op, d, a, b; s32 i, j; u32 len, target; }; /* machine.py: OPS */
enum { MOVI, COPY, ADDI, ADD, SUB, ORI, ANDI, XORI, OR, AND, XOR, NAND, SLLI, SRLI, SRAI, SLL, SRL, SRA, EXTBZ, EXTBS, EXTHZ, EXTHS, MUL, MULI,
       DIV, DIVU, FF1, FL1, STORE, LOAD, MFSPR, MTSPR, NOP, SF, SFI, CMOV, BR, BRI, BF, BNF, JUMP, CALL, JR, CALLR };
enum { DONE, NO_CODE, LIMIT, DIVIDED_BY_0, UNALIGNED, MIXED, STORE_TO_FLASH, WATCHED };

#define FLASH_BYTES (1u << 20)
#define RAM_AT 0xB0000000u
#define RAM_BYTES 0xC000u
#define IO_AT 0xA0000000u
#define IO_BYTES (1u << 22)
#define PERIOD 345000u
#define CYCLES_X10 18

struct machine {
    u8 flash[FLASH_BYTES], flash_width[FLASH_BYTES]; /* the width of a constant's directive at its first byte, else 0 */
    u8 bytewise[FLASH_BYTES];                        /* code that moves bytes whatever they are of */
    s32 at[FLASH_BYTES];                             /* the instruction there, by its place in `ins`, or -1 */
    u8 ram[RAM_BYTES], tag[RAM_BYTES];               /* tag: a store's width, and the byte's place in it << 4 */
    u8 io[IO_BYTES];
    u32 r[32], flag, sr, ms, low;                    /* ms: added to the clock's; low: the least stack pointer */
    u64 ran, limit;
    u32 stopped_at, touched;                         /* the instruction it stopped at, or before; the last address it asked for */
    u32 watch;                                       /* it stops after a store here */
    u32 log_n, log[1 << 20][2];                      /* the stores to the three registers of the OSD's port */
    u32 data, high, select, ms_at, spr_sr, spr_count, spr_mode;
};

static u32 clock_ms(const struct machine *m) { return m->ms + (u32)(m->ran * CYCLES_X10 / 10 / PERIOD); }

static int relation(s32 k, u32 a, u32 b) {
    switch (k) {
    case 0: return a == b;
    case 1: return a != b;
    case 2: return (s32)a <= (s32)b;
    case 3: return (s32)a > (s32)b;
    case 4: return a <= b;
    default: return a > b;
    }
}

static u32 load(struct machine *m, u32 a, u32 w, u32 pc, int *bad) {
    const u8 *from;
    if (a == m->ms_at) return clock_ms(m);
    if (a >= RAM_AT && a + w <= RAM_AT + RAM_BYTES) {
        from = m->ram + (a - RAM_AT);
        const u8 *tag = m->tag + (a - RAM_AT);
        for (u32 i = 0; i < w && !m->bytewise[pc]; i++)
            if (tag[i] && tag[i] != (w | i << 4)) *bad = MIXED;
    } else if (a >= IO_AT) from = m->io + (a - IO_AT) % IO_BYTES;
    else {
        from = m->flash + a % FLASH_BYTES;
        if (m->flash_width[a % FLASH_BYTES] && m->flash_width[a % FLASH_BYTES] != w && !m->bytewise[pc]) *bad = MIXED;
    }
    u32 v = 0;
    for (u32 i = 0; i < w; i++) v |= (u32)from[i] << 8 * i;
    if (*bad) m->touched = a;
    return v;
}

static int store(struct machine *m, u32 a, u32 w, u32 v, u32 pc) {
    if (a >= RAM_AT && a + w <= RAM_AT + RAM_BYTES) {
        for (u32 i = 0; i < w; i++) m->ram[a - RAM_AT + i] = (u8)(v >> 8 * i), m->tag[a - RAM_AT + i] = m->bytewise[pc] ? 0 : (u8)(w | i << 4);
        return DONE;
    }
    if (a < IO_AT) return STORE_TO_FLASH;
    for (u32 i = 0; i < w; i++) m->io[(a - IO_AT + i) % IO_BYTES] = (u8)(v >> 8 * i);
    if ((a == m->data || a == m->high || a == m->select) && m->log_n < 1 << 20) m->log[m->log_n][0] = a, m->log[m->log_n++][1] = v & 0xFF;
    return DONE;
}

u32 machine_size(void) { return sizeof(struct machine); }

/* Runs from pc until `until`; why it stopped. */
u32 machine_run(struct machine *m, const struct ins *all, u32 pc, u32 until) {
    u32 *r = m->r;
    const u64 end = m->ran + m->limit;
    while (pc != until) {
        m->stopped_at = pc;
        if (pc >= FLASH_BYTES || m->at[pc] < 0) return NO_CODE;
        if (m->ran >= end) return LIMIT;
        const struct ins *q = &all[m->at[pc]];
        const u32 a = r[q->a], b = r[q->b], i = (u32)q->i;
        u32 next = pc + q->len, *d = &r[q->d], x;
        int bad = 0;
        m->ran++;
        switch (q->op) {
        case MOVI: *d = i; break;
        case COPY: *d = a; break;
        case ADDI: *d = a + i; break;
        case ADD: *d = a + b; break;
        case SUB: *d = a - b; break;
        case ORI: *d = a | i; break;
        case ANDI: *d = a & i; break;
        case XORI: *d = a ^ i; break;
        case OR: *d = a | b; break;
        case AND: *d = a & b; break;
        case XOR: *d = a ^ b; break;
        case NAND: *d = ~(a & b); break;
        case SLLI: *d = a << i; break;
        case SRLI: *d = a >> i; break;
        case SRAI: *d = (u32)((s32)a >> i); break;
        case SLL: *d = a << (b & 31); break;
        case SRL: *d = a >> (b & 31); break;
        case SRA: *d = (u32)((s32)a >> (b & 31)); break;
        case EXTBZ: *d = a & 0xFF; break;
        case EXTBS: *d = (u32)(s32)(int8_t)a; break;
        case EXTHZ: *d = a & 0xFFFF; break;
        case EXTHS: *d = (u32)(s32)(int16_t)a; break;
        case MUL: *d = a * b; break;
        case MULI: *d = a * i; break;
        case DIV:
        case DIVU:
            if (!b) return DIVIDED_BY_0;
            *d = q->op == DIV ? (u32)((s32)a / (s32)b) : a / b;
            break;
        case FF1: *d = a ? (u32)__builtin_ctz(a) + 1 : 0; break;
        case FL1: *d = a ? 32 - (u32)__builtin_clz(a) : 0; break;
        case STORE:
            x = a + i;
            m->touched = x;
            if (x & (u32)(q->j - 1)) return UNALIGNED;
            if (store(m, x, (u32)q->j, b, pc)) return STORE_TO_FLASH;
            if (x == m->watch) {
                m->stopped_at = next;
                return WATCHED;
            }
            break;
        case LOAD: {
            const u32 w = (u32)q->j & 15;
            x = a + i;
            m->touched = x;
            if (x & (w - 1)) return UNALIGNED;
            u32 v = load(m, x, w, pc, &bad);
            if (bad) return (u32)bad;
            if (q->j & 16) v = w == 1 ? (u32)(s32)(int8_t)v : (u32)(s32)(int16_t)v;
            *d = v;
            break;
        }
        case MFSPR:
            x = a | i;
            *d = x == m->spr_count ? (u32)(m->ran * CYCLES_X10 / 10 % PERIOD) : x == m->spr_mode ? PERIOD : x == m->spr_sr ? m->sr : 0;
            break;
        case MTSPR:
            if ((a | i) == m->spr_sr) m->sr = b;
            break;
        case NOP: break;
        case SF: m->flag = (u32)relation(q->j, a, b); break;
        case SFI: m->flag = (u32)relation(q->j, a, i); break;
        case CMOV: *d = m->flag ? (q->j & 1 ? i : a) : q->j & 2 ? q->target : b; break;
        case BR: if (relation(q->j, a, b)) next = q->target; break;
        case BRI: if (relation(q->j, a, i)) next = q->target; break;
        case BF: if (m->flag) next = q->target; break;
        case BNF: if (!m->flag) next = q->target; break;
        case JUMP: next = q->target; break;
        case CALL: r[9] = next, next = q->target; break;
        case JR: next = a; break;
        case CALLR: r[9] = next, next = a; break;
        }
        r[0] = 0;
        if (r[1] < m->low) m->low = r[1];
        pc = next;
    }
    return DONE;
}
