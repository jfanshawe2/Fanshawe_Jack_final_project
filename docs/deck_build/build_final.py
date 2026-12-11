"""Build the final-presentation deck (python docs/deck_build/build_final.py docs/proposal/When_the_Drone_Is_Wrong_proposal_5min.pptx docs/When_the_Drone_Is_Wrong_Final.pptx results).

Build the final-presentation deck from the proposal deck: keep its style and setup slides, add the results."""
import copy
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

SRC, OUT, RES = sys.argv[1], sys.argv[2], sys.argv[3]   # proposal deck, output, results folder
NAVY, BLUE, LBLUE = RGBColor(0x1F, 0x38, 0x64), RGBColor(0x2E, 0x75, 0xB6), RGBColor(0x9D, 0xC3, 0xE6)
ORANGE, RUST, GREY = RGBColor(0xF4, 0xB1, 0x83), RGBColor(0xC5, 0x5A, 0x11), RGBColor(0x59, 0x59, 0x59)
TINT, LT2, WHITE, INK = RGBColor(0xF2, 0xF5, 0xFA), RGBColor(0xD9, 0xE2, 0xF3), RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0x26, 0x26, 0x26)
GOOD, BAD = RGBColor(0xDE, 0xEB, 0xF7), RGBColor(0xFB, 0xE5, 0xD6)

prs = Presentation(SRC)
DEFS = {'Extra payload': 'Drone made heavier; controllers still assume 1.33 kg', 'Motor 1 thrust lost': 'Motor 1 gives only part of the thrust it is asked for', 'Motor lag': 'Motors reach the commanded thrust gradually, not instantly', 'Sensor delay': 'Controller sees where the drone was a moment ago', 'Crosswind': 'Steady sideways wind plus random gusts'}
old = list(prs.slides)
TMPL = old[3]                      # "3 Classical Controllers": title, subtitle, section tag, slide number


# ---------------------------------------------------------------------------------------------- helpers
def set_runs(shape, texts):
    """Replace the text of the first paragraph's runs in order (keeps their formatting)."""
    runs = shape.text_frame.paragraphs[0].runs
    for r, t in zip(runs, texts):
        r.text = t


def shape_named(slide, name, nth=0):
    return [s for s in slide.shapes if s.name == name][nth]


def find_text(slide, start):
    for s in slide.shapes:
        if s.has_text_frame and s.text_frame.text.startswith(start):
            return s
    raise KeyError(start)


def new_slide(num, title, subtitle, tag, notes):
    s = prs.slides.add_slide(TMPL.slide_layout)
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    shapes = list(TMPL.shapes)
    for shp in shapes[:4] + [shapes[-1]]:
        s.shapes._spTree.append(copy.deepcopy(shp._element))
    t, sub, _, tg, _ = list(s.shapes)
    set_runs(t, [f"{num}  ", title])
    set_runs(sub, [subtitle])
    set_runs(tg, [tag])
    s.notes_slide.notes_text_frame.text = notes
    return s


def text(slide, x, y, w, h, paras, anchor=MSO_ANCHOR.TOP, name=None):
    """paras: list of (runs, opts); runs: list of (text, size, bold, color[, italic])."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, (runs, opts) in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = opts.get("align", PP_ALIGN.LEFT)
        if "after" in opts:
            p.space_after = Pt(opts["after"])
        for run in runs:
            tx, size, bold, color = run[:4]
            r = p.add_run()
            r.text = tx
            f = r.font
            f.name, f.size, f.bold, f.color.rgb = "Calibri", Pt(size), bold, color
            if len(run) > 4:
                f.italic = run[4]
    return tb


def box(slide, x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE, line=None, name=None):
    b = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        b.name = name
    b.fill.solid()
    b.fill.fore_color.rgb = fill
    if line is None:
        b.line.fill.background()
    else:
        b.line.color.rgb = line
        b.line.width = Pt(1)
    b.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        b.adjustments[0] = 0.08
    return b


def numbered(slide, x, y, n, fill=NAVY):
    c = box(slide, x, y, 0.42, 0.42, fill, MSO_SHAPE.OVAL)
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = str(n)
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = "Calibri", Pt(14), True, WHITE
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    return c


def callout(slide, x, y, w, h, label, body, fill=NAVY, label_col=ORANGE, size=15):
    box(slide, x, y, w, h, fill)
    text(slide, x + 0.25, y, w - 0.5, h, [([(label, size, True, label_col), (body, size, False, WHITE)], {})],
         anchor=MSO_ANCHOR.MIDDLE)


def table(slide, x, y, w, h, rows, col_w, cell_fill=None, size=14, first_col_bold=True, left_cols=(0,)):
    """rows[0] is the header. cell_fill(r, c, value) -> (fill, bold, color) or None."""
    nr, nc = len(rows), len(rows[0])
    t = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(h)).table
    for c, cw in enumerate(col_w):
        t.columns[c].width = Inches(cw)
    for r in range(nr):
        t.rows[r].height = Inches(h / nr)
        for c in range(nc):
            cell = t.cell(r, c)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            val = rows[r][c]
            fill, bold, color = (NAVY, True, WHITE) if r == 0 else (WHITE if r % 2 else TINT, c == 0 and first_col_bold, INK if c else NAVY)
            if r > 0 and c > 0 and cell_fill:
                got = cell_fill(r, c, val)
                if got:
                    fill, bold, color = got
            cell.fill.solid()
            cell.fill.fore_color.rgb = fill
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c in left_cols else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = val
            run.font.name, run.font.size, run.font.bold, run.font.color.rgb = "Calibri", Pt(size), bold, color
    return t


def picture(slide, path, x, y, w=None, h=None, name=None, alt=""):
    pic = slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    if name:
        pic.name = name
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


def caption(slide, x, y, w, s):
    text(slide, x, y, w, 0.28, [([(s, 10, False, GREY)], {})])


# ------------------------------------------------------------------------------------ edit kept slides
s1 = old[0]
find_text(s1, "Final Project Proposal").text_frame.paragraphs[0].runs[0].text = "Final Presentation, MECE 4990"
sub = find_text(s1, "Classical control")
set_runs(sub, ["Classical control and reinforcement learning, tested on one simulated drone in MuJoCo"])
s1.notes_slide.notes_text_frame.text = (
    "I compared four ways of controlling a drone, from textbook controllers to reinforcement learning, and found out "
    "which still fly when the drone isn't what the controller thinks it is, and how far ahead each needs to see.")

fleet = old[2]
set_runs(shape_named(fleet, "Text 0"), ["1  "])
fleet.notes_slide.notes_text_frame.text = (
    "Real fleets like Zipline carry a different payload every flight, motors wear and the weather changes, so the "
    "drone is rarely the one its controller was designed for. So I made ours wrong on purpose: heavier payload, a "
    "weakened motor, motor lag, sensor delay and wind, each stepped up until it broke or reached the largest level tested.")

for slide, num, tag in ((old[3], "2  ", "Controllers 1–2 of 4"), (old[4], "3  ", "Controllers 3–4 of 4")):
    set_runs(shape_named(slide, "Text 0"), [num])
    set_runs(find_text(slide, "Controllers"), [tag])

course = old[7]
set_runs(shape_named(course, "Text 0"), ["4  "])
set_runs(find_text(course, "Plan"), ["Setup"])
fair = find_text(course, "Same information")
set_runs(fair, ["Same information and score for all; LQR matched to the geometric controller's response; "
                "10 to 20 seeded runs per setting."])

work = old[9]
set_runs(shape_named(work, "Text 0"), ["6  ", "How We Built It"])
set_runs(shape_named(work, "Text 0", 1), ["Claude Code, HW7/HW8 process: spec first, tests by a separate agent, "
                                          "a fresh agent reviews every stage"])
why = find_text(work, "Why:")
set_runs(why, ["In practice:  ", "6 stages, 173 tests, and 12 failures logged with evidence before any fix. Bugs here "
               "don't crash anything: a wall that isn't solid still gives a result, just a wrong one."])
work.notes_slide.notes_text_frame.text = (
    "This is how I built it, with the HW7 and HW8 process. The spec, with every check and tolerance, came first. One "
    "agent wrote the code and a separate agent wrote the tests from the spec without seeing the code. A fresh agent "
    "reviewed every stage before it was committed, and I checked the results myself. Six stages, 173 tests, and every "
    "failure written down with evidence before fixing it. That mattered, because these bugs don't crash.")

closing = old[11]
set_runs(find_text(closing, "The question"), ["The answer"])
set_runs(find_text(closing, "What we'll deliver"), ["What we found"])
found = find_text(closing, "Breaking point")
paras = found.text_frame.paragraphs
for p, t in zip(paras, ["Drone wrong: PPO with memory holds up best",
                        "Fast and precise: the geometric controller wins",
                        "Seeing ahead: about 1 s of warning; weather only matters at speed"]):
    p.runs[0].text = t
    for extra in p.runs[1:]:
        extra.text = ""
closing.notes_slide.notes_text_frame.text = (
    "So, which controller holds up when the drone is wrong? PPO with memory. But when the drone is "
    "right and the task is fast and precise, the geometric controller wins. And every controller needs about a "
    "second of warning; weather only starts to matter once speed takes that away. Thank you.")

# ------------------------------------------------------------------------------------------ new slides
# 6  What the checks caught
NEW = {}
s = NEW["checks"] = new_slide(7, "What the Checks Caught", "Every stage's review found something, and none of these crashed the code",
              "Agentic workflow",
              "Here's what that process caught. The controllers read the state one step late; the review agent "
              "traced it. The motor lag model blew up during training. The review agent noticed PPO flew through the "
              "opening turned 40 degrees, which halved its clearance; fixing that doubled its wind limit. The wall I "
              "moved for the hidden openings wasn't actually solid: a blind drone 'passed' 44 cm off-centre. And the "
              "shared path planner, which turns the camera's guess of where the opening is into the path every "
              "controller follows, kept re-planning on noisy night frames until the path swung 15 metres sideways. "
              "I only spotted it because all six controllers crashed on exactly the same runs. Reviewers also caught me overstating results three times.")
rows = [["Bug", "What went wrong", "Caught by", "Fix"],
        ["Controllers steered late", "Used the drone's state from 2 ms ago", "Free-fall oracle", "Read the state first"],
        ["Motor-lag model blew up", "Unstable for lags under 1 ms", "Training smoke test", "Exact formula"],
        ["PPO flew turned 40°", "No heading in its reward", "Review agent", "Heading reward"],
        ["Moved wall wasn't solid", "Collision map still had the old wall", "Blind-run check", "Rebuild the map"],
        ["Path planner swung 15 m", "One bad night frame, re-planned every frame", "Identical failures", "Filter + swerve limit"]]
table(s, 0.5, 1.4, 12.33, 3.55, rows, [3.0, 4.2, 2.45, 2.68], size=15, left_cols=(0, 1, 2, 3),
      cell_fill=lambda r, c, v: (GOOD, True, NAVY) if c == 2 and ("oracle" in v or "check" in v) else None)
callout(s, 0.5, 5.2, 12.33, 1.55, "Oracles:  ",
        "answers known before any code ran, with tolerances fixed in advance. Hover thrust = the drone's weight; motors "
        "off falls as ½·g·t²; mirrored commands give a mirrored flight; LQR is MPPI's answer key; a blind run must "
        "match the plain course. 173 tests in all.", size=15)

# 7  Breaking points
s = NEW["faults"] = new_slide(8, "Course A: When the Drone Is Wrong",
              "The first fault level at which most of a controller's runs fail (higher is better)",
              "Course A: drone wrong",
              "First result: the faults. Each number is how much of a fault a controller survives before more than "
              "half its runs fail, so higher is better. The classical controllers sag under payload because they "
              "trust their model. MPPI, which plans ahead, handles timing faults best. And PPO trained with memory "
              "is never the worst and tops or ties four of the five faults. Fixing PPO's heading doubled its wind "
              "limit.")
best = {1: {4, 5, 6}, 2: {4, 6}, 3: {3, 6}, 4: {3}, 5: {1, 2, 4, 6}}
rows = [["Fault", "What it is", "Geometric", "LQR", "MPPI", "PPO one drone", "PPO many drones", "PPO memory"],
        ["Extra payload", DEFS["Extra payload"], "20%", "20%", "20%", "75%", "75%", "75%"],
        ["Motor 1 thrust lost", DEFS["Motor 1 thrust lost"], "50%", "50%", "30%", "never", "40%", "never"],
        ["Motor lag", DEFS["Motor lag"], "0.08 s", "0.08 s", "0.16 s", "0.06 s", "0.12 s", "0.16 s"],
        ["Sensor delay", DEFS["Sensor delay"], "0.06 s", "0.04 s", "0.12 s", "0.06 s", "0.06 s", "0.08 s"],
        ["Crosswind", DEFS["Crosswind"], "6 m/s", "6 m/s", "4 m/s", "6 m/s", "4 m/s", "6 m/s"]]
table(s, 0.5, 1.45, 12.33, 3.4, rows, [1.75, 3.2, 1.15, 1.0, 1.0, 1.35, 1.48, 1.4], size=13, left_cols=(0, 1),
      cell_fill=lambda r, c, v: (GOOD, True, NAVY) if (c - 1) in best[r] else
      ((WHITE if r % 2 else TINT), False, GREY) if c == 1 else None)
caption(s, 0.5, 4.92, 12.33, "Shaded = best in its row. \"never\" = still flying at the largest loss tested (60%). "
        " 10 seeded runs per level; PPO's payload limit is its thrust cap, not what it learned.")
for i, (head, body) in enumerate([("PPO with memory", "never the worst; best or joint-best on 4 of 5 faults"),
                                  ("MPPI", "last to break on timing faults: fails only at 0.16 s lag, 0.12 s delay"),
                                  ("Fixing PPO's heading", "it flew 40° sideways; fixed, one-drone PPO's wind limit went 3 → 6 m/s")]):
    x = 0.5 + i * 4.18
    box(s, x, 5.35, 3.97, 1.3, TINT, MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, x + 0.25, 5.35, 3.5, 1.3, [([(head, 17, True, NAVY)], {"after": 4}), ([(body, 14, False, INK)], {})],
         anchor=MSO_ANCHOR.MIDDLE)

# 8  How far ahead it must see
s = NEW["preview"] = new_slide(10, "Course A: How Far Ahead It Must See",
              "The opening is hidden in a new place every run; the drone only learns where once its camera sees it",
              "Course A: sight",
              "Second: how far ahead does each controller need to see? Each run hides the opening somewhere new, and "
              "a simulated stereo camera, modelled on a real RealSense, only sees it within a set distance. Below "
              "about a metre everyone hits the wall; from about one and a half to two metres everyone gets through. "
              "That's one to two seconds of warning. I then added weather from published sensor data: rain, fog, smoke, "
              "night. On this slow course it made no difference at all; every controller passed every run.")
picture(s, f"{RES}/preview.png", 0.5, 1.5, w=7.7, alt="Success rate against preview distance for six controllers")
caption(s, 0.5, 5.47, 7.7, "Our results: success against how far ahead the drone can see, 20 runs per distance, "
        "Wilson 95% bands")
callout(s, 0.5, 5.9, 12.33, 0.85, "Why weather didn't matter:  ",
        "even smoke, our worst level, leaves about 2.5 m of sight (about 1.8 s), more than any controller needed. Weather "
        "adds noise, not blindness.", size=14)
text(s, 8.6, 1.5, 4.2, 1.6, [([("1.5–3 m", 44, True, BLUE)], {}),
                              ([("of sight is enough at 1.4 m/s: one to two seconds of warning", 15, False, INK)], {})])
text(s, 8.6, 3.15, 4.2, 1.6, [([("120 / 120", 44, True, BLUE)], {}),
                              ([("weather runs passed per controller: on the slow course weather never mattered",
                                 15, False, INK)], {})])
text(s, 8.6, 4.8, 4.2, 0.8, [([("Below 1 m the planner, not the controller, sets the limit. MPPI, many-drones and "
                                 "memory PPO need the most warning.", 13, False, GREY, True)], {})])

# 9  Course B
s = NEW["courseb"] = new_slide(11, "Course B: When the Job Gets Hard",
              "Normal drone, harder job: three hidden openings 4 m apart, flown at 1.5 to 4.5 m/s",
              "Course B: job hard",
              "Because the first course was too easy for weather to matter, I built a harder one: three walls, each "
              "with its own hidden opening, up to a metre apart sideways, flown at a constant speed from 1.5 up to "
              "4.5 metres per second, which is the range of published narrow-gap flights. Same camera, filter and "
              "planner. The PPO policies were retrained for these speeds.")
picture(s, f"{RES}/course_b_render.png", 0.5, 1.45, w=8.2,
        alt="Course B in MuJoCo: three walls with offset openings and the drone's flown path")
caption(s, 0.5, 5.55, 8.2, "Our MuJoCo render: geometric controller at 3.5 m/s; flown path orange, path ahead faded")
callout(s, 0.5, 5.9, 12.33, 0.85, "Why:  ",
        "the first course left almost two seconds of warning even in smoke, so nothing could fail for lack of sight. At "
        "speed, that second disappears.", size=14)
for i, (head, body) in enumerate([("Three hidden openings", "up to 1 m apart sideways, only 4 m apart along the path"),
                                  ("1.5 to 4.5 m/s", "published narrow-gap drone flights reach 3–5 m/s"),
                                  ("Same camera and weather", "PPO retrained for speeds up to 5 m/s")]):
    y = 1.55 + i * 1.45
    numbered(s, 9.05, y, i + 1)
    text(s, 9.6, y - 0.02, 3.25, 1.3, [([(head, 17, True, NAVY)], {"after": 3}), ([(body, 14, False, INK)], {})])

# 10  Speed and weather now matter
s = NEW["speed"] = new_slide(12, "Course B: Speed and Weather Now Matter", "Runs out of 20 that cleared all three walls (higher is better)",
              "Course B: job hard",
              "And now speed and weather matter. At 1.5 metres per second everyone clears all three walls. By 3.5 "
              "only the geometric controller clears every run, and at 4.5 MPPI and two of the PPOs collapse. Smoke "
              "and night leave only two and a half to three metres of sight, under the three to four metres needed at "
              "this speed, so weather now decides outcomes.")
rows = [["Controller", "1.5 m/s", "2.5 m/s", "3.5 m/s", "4.5 m/s", "Smoke, 3.5", "Night, 3.5", "Sight needed"],
        ["Geometric", "20", "20", "20", "20", "11", "12", "3 m"],
        ["LQR", "20", "20", "14", "16", "7", "10", "4 m"],
        ["PPO one drone", "20", "18", "11", "15", "2", "11", "4 m"],
        ["PPO memory", "20", "17", "13", "0", "1", "3", "4 m"],
        ["MPPI", "20", "20", "9", "1", "0", "0", "never"],
        ["PPO many drones", "20", "13", "9", "0", "0", "7", "never"]]


def speed_fill(r, c, v):
    if v.isdigit():
        n = int(v)
        if n == 20:
            return GOOD, True, NAVY
        if n <= 5:
            return BAD, True, RUST
    if v == "never":
        return BAD, True, RUST
    return None


table(s, 0.5, 1.45, 12.33, 3.4, rows, [2.45, 1.3, 1.3, 1.3, 1.3, 1.5, 1.5, 1.68], size=15, cell_fill=speed_fill)
caption(s, 0.5, 4.92, 12.33, "Sight needed at 3.5 m/s, perfect sensor. It can't exceed 4 m here: the walls are 4 m "
        "apart and the planner aims at the next wall.")
callout(s, 0.5, 5.4, 6.0, 1.3, "Speed:  ", "only geometric clears every wall at every speed.", size=15)
callout(s, 6.83, 5.4, 6.0, 1.3, "Weather:  ", "smoke and night (2.5–3 m of sight) now decide who gets through.",
        size=15)

# 13  Course B video: same openings, six controllers
s = NEW["video"] = new_slide(13, "Course B: Same Openings, Six Controllers",
              "One random layout (seed 6) at 3.5 m/s in clear weather; flown path in orange", "Course B: job hard",
              "Here's what that looks like. All six controllers fly exactly the same random openings at 3.5 metres per "
              "second. Geometric, LQR and memory PPO get through all three walls. MPPI clips the second wall, and the "
              "one-drone and many-drones PPOs hit the third, where the openings jump furthest sideways.")
s.shapes.add_movie(f"{RES}/course_b_side_by_side.mp4", Inches(0.5), Inches(1.45), Inches(12.33), Inches(4.27),
                   poster_frame_image=f"{RES}/course_b_side_by_side_poster.jpg", mime_type="video/mp4")
caption(s, 0.5, 5.8, 12.33, "Click to play (11 s). Our MuJoCo runs, rendered by docs/deck_build/make_course_b_video.py.")

# 13  Course B: where every run still succeeded
s = NEW["bfirst"] = new_slide(14, "Course B: Where Every Run Still Succeeded",
              "Each condition pushed alone from 1.5 m/s, clear weather, full sight, where every controller is perfect",
              "Course B: job hard",
              "The same strict table for course B: each condition pushed on its own from the easy baseline, 1.5 "
              "metres per second in clear weather, where every controller is perfect. Speed separates them most: "
              "the geometric controller never lost a run up to 4.5, LQR and MPPI are perfect to 2.5, every PPO only "
              "at 1.5. At the slow speed, weather barely matters: everyone except PPO many drones is perfect even in "
              "smoke. And most controllers need two metres of sight, about one and a third seconds of warning; the "
              "many-drones and memory PPOs need three.")
rows = [["100% success up to", "What it is", "Geometric", "LQR", "MPPI", "PPO one drone", "PPO many drones",
         "PPO memory"],
        ["Speed", "Cruise speed through the three walls (clear weather)", "4.5 m/s", "2.5 m/s", "2.5 m/s",
         "1.5 m/s", "1.5 m/s", "1.5 m/s"],
        ["Weather", "Camera noise, dropped frames and delay (at 1.5 m/s)", "smoke", "smoke", "smoke", "smoke",
         "night", "smoke"],
        ["Sight (shortest)", "How far ahead it can see (at 1.5 m/s)", "2 m", "2 m", "2 m", "2 m", "3 m", "3 m"]]
bestb = {1: {1}, 2: {1, 2, 3, 4, 6}, 3: {1, 2, 3, 4}}
table(s, 0.5, 1.45, 12.33, 2.9, rows, [1.75, 3.2, 1.15, 1.0, 1.0, 1.35, 1.48, 1.4], size=14, left_cols=(0, 1),
      cell_fill=lambda r, c, v: (GOOD, True, NAVY) if (c - 1) in bestb[r] else
      ((WHITE if r % 2 else TINT), False, GREY) if c == 1 else None)
caption(s, 0.5, 4.42, 12.33, "Shaded = best in its row. Weather from mildest to worst: clear, fog, rain, dense fog, "
        "night, smoke (smoke = perfect even at the worst level). 20 runs per level.")
box(s, 0.5, 4.85, 12.33, 1.9, TINT, MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, 0.8, 4.95, 11.8, 1.75, [
    ([("Why geometric beats PPO at speed", 17, True, NAVY)], {"after": 4}),
    ([("Exact physics:  ", 14, True, BLUE), ("turns the path's acceleration straight into thrust and tilt; at 2.5 m/s it "
      "passes within about 1\u00a0cm of centre, the PPOs 3–4\u00a0cm off", 14, False, INK)], {"after": 2}),
    ([("Thrust headroom:  ", 14, True, BLUE), ("it can use up to about 4× hover thrust (53° tilt at 4.5 m/s); PPO is "
      "capped at 1.6×", 14, False, INK)], {"after": 2}),
    ([("Practice:  ", 14, True, BLUE), ("PPO trained on gentle point-to-point paths, rarely sharp slalom swerves, and "
      "retraining it for speed cost precision", 14, False, INK)], {})])

# 11  The trade-off
s = NEW["trade"] = new_slide(15, "The Trade-Off", "No controller wins both tests", "Takeaway",
              "So the headline is a trade-off. When the drone is wrong, PPO with memory is the one to have: it never "
              "broke even with 60 percent of a motor's thrust gone. But on the fast course it scored zero at 4.5 "
              "metres per second, because it hits its thrust limit on the hard start. The geometric controller is the "
              "opposite: perfect at every speed, but it trusts its model, so 20 percent extra payload is enough to "
              "make it fail. For a fleet, that argues for training with memory and keeping exact physics for fast, "
              "precise flying.")
for i, (head, who, wins, cost) in enumerate([
        ("When the drone is wrong", "PPO with memory",
         ["Still flying with 60% of a motor's thrust lost", "Best or joint-best on 4 of 5 faults, never the worst"],
         "But: 0/20 at 4.5 m/s. It hits its thrust cap on the hard start ramp."),
        ("When the task is fast", "Geometric controller",
         ["20/20 at every speed up to 4.5 m/s", "Tilts 53° with thrust to spare; misses by under 10 cm"],
         "But: fails at 20% extra payload. It trusts its model of the drone.")]):
    x = 0.5 + i * 6.33
    box(s, x, 1.45, 6.0, 0.55, NAVY if i == 0 else BLUE)
    text(s, x + 0.25, 1.45, 5.5, 0.55, [([(head, 17, True, WHITE)], {})], anchor=MSO_ANCHOR.MIDDLE)
    box(s, x, 2.0, 6.0, 3.15, TINT)
    paras = [([(who, 28, True, NAVY)], {"after": 8})]
    paras += [([(w, 16, False, INK)], {"after": 6}) for w in wins]
    paras += [([(cost, 16, True, RUST)], {"after": 0})]
    text(s, x + 0.3, 2.2, 5.4, 2.85, paras)
callout(s, 0.5, 5.45, 12.33, 1.25, "For a fleet:  ",
        "train on many drones with memory to survive faults, and keep an exact-physics controller for fast, precise "
        "flying. Partly our setup: PPO's thrust was capped at 1.6× hover.", size=15)

# 12  Limits
s = NEW["limits"] = new_slide(17, "What We Can't Claim Yet", "The limits that matter most", "Limits",
              "Three limits. The drone knows exactly where it is, and its camera ignores tilt, so a real drone would "
              "do worse. Everything is one simulator, so it isn't tested on real hardware. And I didn't run the "
              "general AI models as controllers: a drone needs a correction every few milliseconds, and an API call "
              "takes seconds, so any answer would already be out of date by the time it arrived. I didn't expect it "
              "to work, so I left it out.")
cards = [("Perfect self-knowledge", "The drone knows its true position, and the camera ignores tilt. A real drone "
          "would do worse."),
         ("One simulator", "Everything is in MuJoCo; nothing is tested on real hardware or a second simulator."),
         ("Why no AI models", "A drone needs a correction every few milliseconds; an API call takes seconds, so any "
          "answer would already be out of date.")]
for i, (head, body) in enumerate(cards):
    x = 0.5 + i * 4.18
    last = i == 2
    box(s, x, 1.6, 3.97, 3.4, NAVY if last else TINT, MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, x + 0.3, 1.6, 3.4, 3.4,
         [([(head, 21, True, ORANGE if last else NAVY)], {"after": 12}), ([(body, 17, False, WHITE if last else INK)], {})],
         anchor=MSO_ANCHOR.MIDDLE)

# 4  Three versions of PPO
s = NEW["versions"] = new_slide(4, "Three Versions of PPO",
              "Same algorithm and reward terms; what changes is what it practises on and what it can see", "Controllers: PPO",
              "PPO came in three versions. The one-drone version practises only on the normal drone. The many-drones "
              "version practises on a different, randomly faulty drone every flight: heavier, a weak motor, lag, "
              "delay, wind, each switched on half the time. It has to find one way of flying that works for all of "
              "them, without knowing which one it's in. The memory version practises on the same faulty drones but "
              "also sees its last half second of readings, so it can work out how this particular drone is "
              "responding, say that one motor is weak, and adjust mid-flight, a bit like a pilot feeling a heavy "
              "drone. That's the idea behind it.")
versions = [
    ("PPO one drone", NAVY, "the normal drone only, on random practice paths",
     "where it is against the path, right now",
     "Precise on the drone it knows, with no reason to cope with faults."),
    ("PPO many drones", BLUE, "a new random faulty drone every flight: up to 50% extra payload, 30% motor loss, "
     "0.06\u00a0s lag, 0.04\u00a0s delay, 3\u00a0m/s wind",
     "the same as one drone",
     "Must find one way of flying that suits them all, without knowing which drone it's in."),
    ("PPO memory", RUST, "the same random faulty drones",
     "also its last 0.5 s of readings (25 of them)",
     "Can tell how this drone responds (heavy? weak motor?) and adapt mid-flight, like a pilot feeling the controls."),
]
for i, (head, col, prac, sees, result) in enumerate(versions):
    x = 0.5 + i * 4.18
    box(s, x, 1.45, 3.97, 0.6, col)
    text(s, x + 0.25, 1.45, 3.5, 0.6, [([(head, 19, True, WHITE)], {})], anchor=MSO_ANCHOR.MIDDLE)
    box(s, x, 2.05, 3.97, 3.15, TINT)
    text(s, x + 0.25, 2.25, 3.5, 2.85, [
        ([("Practises on:  ", 15, True, NAVY), (prac, 15, False, INK)], {"after": 10}),
        ([("Sees:  ", 15, True, NAVY), (sees, 15, False, INK)], {"after": 10}),
        ([(result, 15, True, col)], {})])
callout(s, 0.5, 5.5, 12.33, 0.95, "Why it matters:  ",
        "memory turns \"cope with every drone on average\" into \"notice which drone this is, then fly it\".", size=15)

# 5  The two courses
s = NEW["courses"] = new_slide(5, "The Two Courses",
              "Course A asks: is the drone wrong? Course B asks: is the job hard? Both test sight and weather",
              "Setup",
              "We flew two courses. Course A has one wall, flown at about 1.4 metres per second. For the fault tests "
              "the opening sits in the centre and one fault is turned up at a time. For the sight and weather tests "
              "the opening is moved to a random place every run, so the drone has to see it before it can aim. "
              "Course B is the harder one: three walls four metres apart, each opening placed at random every run, so "
              "it becomes a slalom, flown at 1.5 up to 4.5 metres per second. A flight fails if it hits the ground or "
              "a wall, flips over, or strays more than a metre from its path.")
course_a = [sh for sh in old[7].shapes if sh.shape_type == 13][0]
import io
picture(s, io.BytesIO(course_a.image.blob), 0.5, 1.45, w=6.0, h=3.0, alt="Course A in MuJoCo: one wall with an opening")
picture(s, f"{RES}/course_b_render.png", 6.83, 1.45, w=6.0, h=3.0,
        alt="Course B in MuJoCo: three walls with randomly placed openings")
caption(s, 0.5, 4.5, 6.0, "Course A in MuJoCo (our render)")
caption(s, 6.83, 4.5, 6.0, "Course B, one random layout (our render); flown path orange")
for x, head, lines in ((0.5, "Course A, is the drone wrong? One wall, 1.4 m/s",
                        [("Fault tests:  ", "opening fixed in the centre, one fault at a time"),
                         ("Sight and weather tests:  ", "opening placed at random every run (up to 0.5 m sideways, "
                          "0.2 m up or down)")]),
                       (6.83, "Course B, is the job hard? Three walls, 1.5–4.5 m/s",
                        [("Every run:  ", "each opening placed at random, independently"),
                         ("So:  ", "consecutive openings can be 1 m apart sideways, a slalom at speed")])):
    paras = [([(head, 18, True, NAVY)], {"after": 6})]
    paras += [([(a, 14, True, BLUE), (b, 14, False, INK)], {"after": 4}) for a, b in lines]
    text(s, x, 4.85, 6.0, 1.3, paras)
callout(s, 0.5, 6.25, 12.33, 0.6, "Fails if:  ",
        "it hits the ground or a wall, flips past 90°, or strays over 1 m from its path. 10–20 seeded runs per "
        "setting.", size=14)

# 9  Last level passed, in real units
s = NEW["lastlevel"] = new_slide(9, "Course A: Where Every Run Still Succeeded",
              "The highest fault level at which all 10 runs succeeded, at that level and every level below "
              "(higher is better)", "Course A: drone wrong",
              "Here's the strict version: the highest level where every single run succeeded, at that level and "
              "every level below, in real units. The classical controllers and MPPI only carry 0.13 kilograms "
              "extra on a 1.3 kilogram drone without losing a run; every PPO carries 0.66. The one-drone and "
              "memory PPOs never lost a run even with 7.8 newtons of motor one's 13 newtons gone, the most I "
              "tested. MPPI, interestingly, already loses a run at the smallest motor loss. The next level up is "
              "where the first run failed.")
rows = [["100% success up to", "What it is", "Geometric", "LQR", "MPPI", "PPO one drone", "PPO many drones",
         "PPO memory"],
        ["Extra payload", DEFS["Extra payload"], "0.13 kg", "0.13 kg", "0.13 kg", "0.66 kg", "0.66 kg", "0.66 kg"],
        ["Motor 1 thrust lost", DEFS["Motor 1 thrust lost"] + " (max 13 N)", "5.2 N", "5.2 N", "0 N*", "≥ 7.8 N", "3.9 N", "≥ 7.8 N"],
        ["Motor lag", DEFS["Motor lag"], "0.06 s", "0.06 s", "0.12 s", "0.04 s", "0.08 s", "0.12 s"],
        ["Sensor delay", DEFS["Sensor delay"], "0.04 s", "0.02 s", "0.06 s", "0.02 s", "0.04 s", "0.06 s"],
        ["Crosswind", DEFS["Crosswind"], "4 m/s", "3 m/s", "2 m/s", "4 m/s", "2 m/s", "3 m/s"]]
best2 = {1: {4, 5, 6}, 2: {4, 6}, 3: {3, 6}, 4: {3, 6}, 5: {1, 4}}
table(s, 0.5, 1.45, 12.33, 3.4, rows, [1.75, 3.2, 1.15, 1.0, 1.0, 1.35, 1.48, 1.4], size=13, left_cols=(0, 1),
      cell_fill=lambda r, c, v: (GOOD, True, NAVY) if (c - 1) in best2[r] else (BAD, True, RUST) if v == "0 N*" else
      ((WHITE if r % 2 else TINT), False, GREY) if c == 1 else None)
caption(s, 0.5, 4.92, 12.33, "Shaded = best in its row. The next level tested is where the first run failed. ≥ = no "
        "run failed at any level tested. *MPPI lost a run at the smallest motor loss tested (10%, 1.3 N).")
for i, (big, label) in enumerate([("5×", "more payload than the model-based controllers, with no run lost (every PPO)"),
                                  ("7.8 N", "of motor 1's 13 N gone, and PPO one drone and memory never lost a run"),
                                  ("0.12 s", "of motor lag with no run lost: MPPI and PPO memory, twice the classical")]):
    x = 0.5 + i * 4.18
    box(s, x, 5.35, 3.97, 1.35, TINT, MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, x + 0.25, 5.35, 3.5, 1.35, [([(big, 28, True, BLUE)], {"after": 2}), ([(label, 14, False, INK)], {})],
         anchor=MSO_ANCHOR.MIDDLE)

# 14  Closing the gap
s = NEW["gap"] = new_slide(16, "Closing the Gap: Precise PPO at Speed", "What our results point to", "Next steps",
              "How could PPO match the classical controllers at speed? Two quick fixes our results point to: raise "
              "its thrust limit, since memory PPO failed at 4.5 metres per second by hitting it, and practise on "
              "fast slaloms rather than gentle random paths. The most promising idea is to let the geometric "
              "controller fly and have PPO learn only a correction for the faults: exact physics at speed, and the "
              "learned robustness.")
for i, (head, body) in enumerate([("Raise its thrust limit", "Capped at 1.6× hover; memory PPO failed at 4.5 m/s "
                                   "by hitting it."),
                                  ("Practise on fast slaloms", "Its practice paths were gentle; course B needs sharp "
                                   "swerves.")]):
    y = 1.6 + i * 1.9
    numbered(s, 0.5, y + 0.05, i + 1)
    text(s, 1.1, y, 6.6, 1.7, [([(head, 20, True, NAVY)], {"after": 4}), ([(body, 17, False, INK)], {})])
box(s, 8.0, 1.5, 4.83, 3.75, NAVY, MSO_SHAPE.ROUNDED_RECTANGLE)
text(s, 8.35, 1.5, 4.15, 3.75, [([("Most promising", 15, True, LBLUE)], {"after": 6}),
                               ([("Let the geometric controller fly; PPO learns only a correction for faults", 20, True,
                                  ORANGE)], {"after": 10}),
                               ([("Exact physics at speed, learned robustness to faults.", 16, False, WHITE)], {})],
     anchor=MSO_ANCHOR.MIDDLE)

# ----------------------------------------------------------------------------------- order and delete
order = ([old[0], old[2], old[3], old[4], NEW["versions"], NEW["courses"], old[9]]
         + [NEW[k] for k in ("checks", "faults", "lastlevel", "preview", "courseb", "speed", "video", "bfirst", "trade", "gap",
                             "limits")] + [old[11]] + old[12:])
keep = {id(x) for x in order}
lst = prs.slides._sldIdLst
ids = {id(sl): el for sl, el in zip(prs.slides, list(lst))}
for sl, el in list(zip(prs.slides, list(lst))):
    if id(sl) not in keep:
        prs.part.drop_rel(el.rId)
for el in list(lst):
    lst.remove(el)
for sl in order:
    lst.append(ids[id(sl)])
prs.save(OUT)

# the proposal deck's package never declared .jpg; PowerPoint tolerates it, strict readers don't
import shutil
import zipfile
tmp = OUT + ".tmp"
with zipfile.ZipFile(OUT) as zi, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zo:
    for item in zi.infolist():
        data = zi.read(item.filename)
        if item.filename == "[Content_Types].xml" and b'Extension="jpg"' not in data:
            data = data.replace(b"<Default ", b'<Default Extension="jpg" ContentType="image/jpeg"/><Default ', 1)
        zo.writestr(item, data)
shutil.move(tmp, OUT)
print("saved", OUT, "slides:", len(order))
