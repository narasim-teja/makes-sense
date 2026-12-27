/* The program round the worlds: when the model steps and the picture is drawn, the buttons, world mode, and what a computer asks.
   It is the same on every display; what a display does for it is in display.h. tiles.chip has its numbers (program, plan) and the
   rule of the buttons (buttons), eco_net.c is the step, picture.h what draws it.

   A request is op | argument << 8 (tiles.chip.program.OPS), and answers two words, 0 unless told otherwise:
   START k   a world in biome k of the blob, from ECO_SEED;
   RUN n     the tick steps it (0: it stands still);
   SHOW n    the tick draws it (0: the screen is the firmware's again);
   WORLD n   world mode on or off (below); answers 0, then bits: the mode is on, the panel is held, a source is seen;
   NEW s     a new world from seed s in the next biome in turn, running or not as the last one was;
   YEAR n    a year lasts n minutes (at most ECO_YEAR_MOST; 0: ECO_YEAR_MINUTES again); answers the ms from a step to the
             next, then the minutes. It holds until the image is replaced or the monitor loses its power;
   BUTTON n  press n (tiles.garden.ACTIONS; 0: none) until told otherwise;
   READ k    answers report word k, then world word k (the head, the land, the state);
   STEPS n   n steps at once; answers the last one's cycles, then the state's hash;
   HASH      answers the state's hash, then the step count;
   CELLS n   the first n cells of a frame drawn at once; answers their cycles, then what the last was drawn from;
   STOP      the world stands still.
   One that needs a world, a land or a picture that is not there answers REFUSED.

   The year. The model learned one step of a world whose day is ECO_DAY steps and whose year is ECO_YEAR: the day and the
   year it reads always came from one step count, and warmth, snow and hunger moved so much a step against them. So the
   clocks stay the step count, and the year's length is how often a step starts (step_due): at 40 minutes, 4 a second. A
   chip too busy to start one in time makes the year longer; it never skips a clock ahead.

   The columns, act and fate stages write what a frame shows, so the three run with no frame between them. */
#include "program.h"
#include "display.h"
#include "eco_net.h"
#include "picture.h"

_Static_assert(MENU_KEY == 0 && NEW_KEY == 2 && CHORD == (BUTTON_SUN | BUTTON_SEEDS), "display.h names the buttons as tiles.chip.buttons has them");

/* the blob's header: its magic, its length, its CRC-32, its number of lands */
#define BLOB_WORD(k) (*(volatile const u32 *)BLOB(4 * (k)))
#define BLOB_MAGIC BLOB_WORD(0)
#define BLOB_LANDS BLOB_WORD(3)

#define HEAD(name) WORLD(ECO_W_##name)
#define REPORT_WORD(k) (*(volatile u32 *)GRAM(ECO_REPORT_AT + 4 * (k)))
#define REPORT(name) REPORT_WORD(ECO_R_##name)
#define STAGE_WORDS ECO_R_STAGE_WEATHER                                 /* the report's first stage word */
#define WORLD_WORDS (ECO_HEAD_WORDS + ECO_LAND_WORDS + ECO_STATE_WORDS) /* the words READ may answer from the head on */
#define FIRST_WRITES ECO_STAGE_COLUMNS                                  /* the first stage that writes the state */

/* ---- when steps start ---- */

static u32 year_asked; /* minutes, by YEAR; 0: ECO_YEAR_MINUTES */
static u32 due_ms;     /* when the last step was due */

static u32 year_minutes(void) { return year_asked ? year_asked : ECO_YEAR_MINUTES; }
u32 program_step_ms(void) { return (year_minutes() * 60000 + ECO_YEAR / 2) / ECO_YEAR; }

/* Steps are due program_step_ms apart, so a late one does not move the next; one more than a whole step late lets the time
   it lost go, and the world never runs fast to catch up. */
static int step_due(void) {
    u32 ms = display_ms(), every = program_step_ms(), since = ms - due_ms;
    if (since < every) return 0;
    due_ms = since < 2 * every ? due_ms + every : ms;
    return 1;
}

/* the frame's schedule: a frame under way and its next cell, frames drawn, the ms the last one began */
static u32 drawing, next_cell, frames, began, frame_cycles;

/* the step has written part of what a frame must see whole: no frame begins */
static int half_written(void) { return HEAD(RUNNING) && HEAD(STAGE) > FIRST_WRITES; }

/* ---- world mode: the worlds keep the panel lit when the source goes, and give it back ----

   With world mode on, once no source is seen the panel is held, and the picture stays on it. The moment a source is seen again
   the panel is let go, before anything else: it is never held with a signal. After LIMIT_MS without one it is let go too and
   world mode ends, so the firmware's own no-signal path puts the monitor to sleep. World mode off is the monitor as it was. */
static u32 world_mode, source, held, lost_ms;
static void world_mode_set(u32 on);

static void panel(u32 on) {
    if (on) panel_hold();
    else panel_release();
    held = on;
}

static void standalone(void) {
    u32 ms = display_ms();
    source = source_seen() != 0;
    if (source) {
        panel(0); /* first: never held with a signal */
        lost_ms = ms;
        return;
    }
    if (!world_mode) return;
    if (ms - lost_ms >= LIMIT_MS) { /* long enough: the monitor sleeps as it would have */
        panel(0);
        world_mode = 0;
        return;
    }
    panel(1);
}

/* ---- between steps ----

   When a step is done its time is kept and the interval since the one before. What moves is drawn a fraction of the way
   through the last step's movement: the time since the step over that interval, at most the whole way. */
static u32 step_ms, step_period; /* 0: no step yet, drawn where they are */

static s32 glide_phase(u32 ms) {
    u32 since = ms - step_ms;
    if (!step_period || since >= step_period) return (s32)LANDSCAPE_GLIDE_ONE;
    return (s32)(since * LANDSCAPE_GLIDE_ONE / step_period);
}

/* ---- sprouts, whose seeds are seen to fly in (tiles.landscape.flight) ----

   For each column the ms since its plant sprouted: SPROUT_BARE while it has none, LANDSCAPE_LANDED once its seed is down (or
   it stood there when the world started). A step's end looks for new plants, a frame's start lets the ms pass. */
#define SPROUTED ((u16 *)GRAM(ECO_SPROUTED_AT))
#define SPROUT_BARE (LANDSCAPE_LANDED - 1u)
#define SPROUT_DOWN (LANDSCAPE_SEED_FLIGHT + 7u * LANDSCAPE_SEED_WAIT)

static int planted(u32 c) { return eco_kind(c) != 0; }

static void sprouts_forget(void) {
    for (u32 c = 0; c < ECO_COLS; c++) SPROUTED[c] = planted(c) ? LANDSCAPE_LANDED : SPROUT_BARE;
}

static void sprouts_look(void) {
    for (u32 c = 0; c < ECO_COLS; c++) {
        if (!planted(c)) SPROUTED[c] = SPROUT_BARE;
        else if (SPROUTED[c] == SPROUT_BARE) SPROUTED[c] = 0;
    }
}

static void sprouts_age(u32 ms) {
    for (u32 c = 0; c < ECO_COLS; c++) {
        u32 age = SPROUTED[c];
        if (age < SPROUT_BARE) SPROUTED[c] = (u16)(age + ms < SPROUT_DOWN ? age + ms : LANDSCAPE_LANDED);
    }
}

/* ---- the step, a stage at a time ---- */

/* one stage, timed; at a step's end the step's totals */
u32 program_stage(void) {
    u32 stage = HEAD(STAGE);
    u32 start = display_cycles();
    u32 done = eco_stage(stage);
    u32 took = display_cycles() - start;
    REPORT_WORD(STAGE_WORDS + stage) = took;
    REPORT(TOTAL) += took;
    if (!done) {
        HEAD(STAGE) = stage + 1;
        return 0;
    }
    u32 step = 0;
    for (u32 k = 0; k < ECO_STAGES; k++) step += REPORT_WORD(STAGE_WORDS + k);
    REPORT(LAST) = step;
    if (step > REPORT(MAX)) REPORT(MAX) = step;
    REPORT(STEPS) = HEAD(STEPS);
    REPORT(T) = HEAD(T);
    HEAD(STAGE) = 0;
    u32 ms = display_ms();
    step_period = step_ms ? ms - step_ms : 0, step_ms = ms;
    picture_step();
    sprouts_look();
    return 1;
}

/* The next stage, if it may run now: one that took longer than the `left` cycles the last time waits for a tick of its own;
   a step's first waits until the step is due. Whether it ran. */
static int stage_within(u32 left) {
    if (HEAD(MAGIC) != ECO_MAGIC || !HEAD(RUNNING)) return 0;
    u32 stage = HEAD(STAGE);
    if (REPORT_WORD(STAGE_WORDS + stage) > left) return 0;
    if (stage == 0 && !step_due()) return 0;
    program_stage();
    return 1;
}

/* ---- a world begins ---- */

static void land_now(void) { picture_land(HEAD(LAND), HEAD(SEED)); }

/* a world has just started: nothing glides, nothing sprouts, no frame is under way, and the next draws every cell */
static void world_begin(void) {
    land_now();
    picture_forget();
    step_ms = step_period = 0;
    picture_step();
    sprouts_forget();
    drawing = 0;
    frames = 0;
    picture_again();
}

void program_start(u32 land) {
    HEAD(RUNNING) = 0;
    for (u32 k = 0; k < ECO_REPORT; k++) REPORT_WORD(k) = 0;
    eco_start(land);
    world_begin();
}

void program_new(u32 land, u32 seed) {
    eco_new(land, seed);
    world_begin();
}

/* the next biome in turn, from this seed */
static u32 pressing, press_until; /* a short press lasts until this step */
static void world_next(u32 seed) {
    u32 land = HEAD(LAND) + 1;
    program_new(land < BLOB_LANDS ? land : 0, seed);
    pressing = 0; /* a press was the last world's */
}

/* ---- drawing ---- */

static u32 showing;     /* SHOW: the picture is to be on the canvas */
static u32 writes_seen; /* canvas_writes() when our glyphs were last loaded */

/* Whether there is a world to show and the canvas may be written now, with the picture's solid glyphs in it. A world that is no more
   gives the screen back. When the firmware has had the canvas, or has written where our glyphs are (its fonts share that memory; the
   count covers a write with no window of its own showing too), they are loaded again and every cell is drawn again, from a new frame. */
static int canvas_ready(void) {
    if (!showing) return 0;
    if (HEAD(MAGIC) != ECO_MAGIC) {
        showing = 0;
        canvas_give();
        return 0;
    }
    const enum canvas_state is = canvas_take();
    if (is == CANVAS_BUSY) return 0;
    const u32 writes = canvas_writes();
    if (is == CANVAS_OURS && writes == writes_seen) return 1;
    if (is == CANVAS_EMPTY) picture_reset();
    else picture_again(), REPORT(REDRAWS)++;
    writes_seen = writes;
    picture_glyphs();
    drawing = 0;
    return 1;
}

void program_look(u32 ms, u32 clock) {
    sprouts_age(ms - began);
    began = ms;
    struct picture_moment m = {
        HEAD(LAND), HEAD(SEED), HEAD(T), clock / LANDSCAPE_FLICKER_MS, glide_phase(ms), SPROUTED,
    };
    picture_moment(&m);
    picture_palette();
}

/* A slice of a frame: a frame begins (its view of the world now, then its palette) once the last one is done and
   LANDSCAPE_FRAME_MS have passed since it began; then cells until LANDSCAPE_SLICE_CYCLES have gone (cells that need nothing cost
   next to nothing: a still frame is one slice). */
static void draw(void) {
    if (!canvas_ready()) return;
    u32 t0 = display_cycles(), took;
    if (!drawing) {
        u32 ms = display_ms();
        if (half_written() || (frames && ms - began < LANDSCAPE_FRAME_MS)) return;
        program_look(ms, ms);
        picture_open();
        next_cell = 0, drawing = 1, frame_cycles = 0;
    }
    do {
        u32 end = next_cell + LANDSCAPE_SLICE < LANDSCAPE_CELLS ? next_cell + LANDSCAPE_SLICE : LANDSCAPE_CELLS;
        picture_cells(next_cell, end);
        next_cell = end;
        took = display_cycles() - t0;
    } while (next_cell < LANDSCAPE_CELLS && took < LANDSCAPE_SLICE_CYCLES);
    frame_cycles += took;
    if (took > REPORT(SLICE_MAX)) REPORT(SLICE_MAX) = took;
    if (next_cell < LANDSCAPE_CELLS) return;
    frames++, drawing = 0;
    REPORT(FRAMES) = frames, REPORT(FRAME_LAST) = frame_cycles;
    if (frame_cycles > REPORT(FRAME_MAX)) REPORT(FRAME_MAX) = frame_cycles;
    canvas_show();
}

/* ---- the monitor's buttons (tiles.chip.buttons.Buttons is the rule) ----

   In world mode a short press of button k presses its action (RAIN, SUN, SEED, CALL) for PRESS_STEPS world steps; SEED held alone
   for LONG_MS starts a new world; holding the menu button for LONG_MS ends world mode while it is still down, so the firmware
   sees it and opens its menu. Out of world mode the firmware has the buttons, but a chord button pressed alone is held back
   CHORD_MS for the other, and a chord formed in that time is held back until both are up; held LONG_MS it starts world mode. */
#define BUTTONS 4u
static u32 keys_down, key_since[BUTTONS], chord_since, waiting_since, waiting, formed;

static void world_mode_set(u32 on) {
    world_mode = on;
    lost_ms = display_ms();
    if (!on) panel(0);
    buttons_keep(on);
}

/* A held SEED asks for one new world, and is then no press (buttons). Another button with it, or world mode starting while it
   is down (the chord has it too), and it is no such hold. Asked before keys_down takes this tick's buttons. */
static u32 holding;

static void seed_held(u32 ms, u32 down) {
    const u32 seed = 1u << NEW_KEY;
    if (!world_mode || down != seed) holding = 0;
    else if (!(keys_down & seed)) holding = 1;
    if (!holding || ms - key_since[NEW_KEY] < LONG_MS) return;
    holding = 0;
    if (HEAD(MAGIC) == ECO_MAGIC) world_next(eco_next_seed(ms));
}

static void buttons(void) {
    u32 ms = display_ms(), down = buttons_down(), t = HEAD(T);
    for (u32 k = 0; k < BUTTONS; k++) {
        u32 b = 1u << k;
        if (down & b && !(keys_down & b)) key_since[k] = ms;
        if (world_mode && keys_down & b && !(down & b) && ms - key_since[k] < LONG_MS) {
            HEAD(ACTION) = k + 1; /* tiles.garden.ACTIONS: RAIN, SUN, SEED, CALL */
            press_until = t + PRESS_STEPS, pressing = 1;
        }
    }
    if (world_mode && down >> MENU_KEY & 1 && ms - key_since[MENU_KEY] >= LONG_MS) world_mode_set(0);
    seed_held(ms, down);
    u32 held = down & CHORD;
    if (!held) waiting = formed = 0;
    else if (!(keys_down & CHORD)) waiting = 1, waiting_since = ms;
    if (waiting && held == CHORD) formed = 1;
    if (waiting && !formed && ms - waiting_since >= CHORD_MS) waiting = 0;
    if (held != CHORD) chord_since = ms;
    else if (!world_mode && ms - chord_since >= LONG_MS) world_mode_set(1);
    keys_down = down;
    buttons_keep(world_mode || waiting);
    if (pressing && (s32)(t - press_until) >= 0) HEAD(ACTION) = 0, pressing = 0;
}

/* ---- the tick ---- */

/* It holds the monitor's own firmware for about LANDSCAPE_TICK_CYCLES, or for one stage that takes longer. */
void program_tick(void) {
    standalone();
    buttons();
    u32 start = display_cycles(), used = 0;
    do { /* the first thing done may take what it takes; after it, only what fits */
        u32 before = frames + next_cell + drawing;
        draw();
        if (frames + next_cell + drawing == before && !stage_within(used ? LANDSCAPE_TICK_CYCLES - used : 0xFFFFFFFFu)) break;
        used = display_cycles() - start;
    } while (used < LANDSCAPE_TICK_CYCLES);
}

/* ---- the requests ---- */

void program_forget(void) {
    panel(0);
    buttons_keep(0);
    HEAD(MAGIC) = HEAD(RUNNING) = 0;
}

static void cells_at_once(u32 n) { /* a whole frame counts */
    if (n > LANDSCAPE_CELLS) n = LANDSCAPE_CELLS;
    u32 t0 = display_cycles(), ms = display_ms();
    program_look(ms, ms);
    picture_open();
    picture_cells(0, n);
    drawing = 0;
    if (n == LANDSCAPE_CELLS) frames++, canvas_show();
    u32 took = display_cycles() - t0;
    display_answer(took, n ? picture_hash(n - 1) : 0);
}

static void steps(u32 n) {
    HEAD(RUNNING) = 0;
    while (n--)
        while (!program_stage()) {}
    display_answer(REPORT(LAST), eco_hash());
}

/* whether what a request needs is missing: a world for any but YEAR and START, a land in the blob, a picture to show */
static int refused(u32 op, u32 arg) {
    if (op == ECO_OP_YEAR) return 0;
    if (op == ECO_OP_START) return BLOB_MAGIC != ECO_MAGIC || arg >= BLOB_LANDS;
    if (HEAD(MAGIC) != ECO_MAGIC) return 1;
    if (op == ECO_OP_SHOW) return !picture_there();
    return op == ECO_OP_CELLS && (!picture_there() || !canvas_ready());
}

void program_request(u32 asked) {
    const u32 op = asked & 0xFF, arg = asked >> 8;
    if (refused(op, arg)) {
        display_answer(REFUSED, 0);
        return;
    }
    switch (op) {
    case ECO_OP_START: program_start(arg); break;
    case ECO_OP_NEW: world_next(arg); break;
    case ECO_OP_RUN: HEAD(RUNNING) = arg != 0; break;
    case ECO_OP_SHOW:
        showing = arg != 0;
        if (!showing) canvas_give();
        else canvas_ready();
        break;
    case ECO_OP_CELLS: cells_at_once(arg); break;
    case ECO_OP_STEPS: steps(arg); break;
    case ECO_OP_BUTTON: HEAD(ACTION) = arg < ECO_ACTIONS ? arg : 0; break;
    case ECO_OP_READ: display_answer(arg < ECO_REPORT ? REPORT_WORD(arg) : 0, arg < WORLD_WORDS ? WORLD(arg) : 0); break;
    case ECO_OP_HASH: display_answer(eco_hash(), HEAD(T)); break;
    case ECO_OP_WORLD:
        world_mode_set(arg != 0);
        display_answer(0, world_mode | held << 1 | source << 2);
        break;
    case ECO_OP_YEAR:
        if (arg <= ECO_YEAR_MOST) year_asked = arg;
        display_answer(program_step_ms(), year_minutes());
        break;
    default: HEAD(RUNNING) = 0; break;
    }
}
