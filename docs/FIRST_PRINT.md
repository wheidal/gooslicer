# Your first prints with gooslicer

A checklist for the first prints on a new resin printer, and what to change when
something goes wrong. It's general advice for MSLA (LCD) resin printers. For
anything specific to your printer (levelling, the vat, the release film, the
camera), the printer's manual wins.

## Safety first

- Uncured resin irritates skin and eyes, and many people become sensitised to it
  over time. Wear **nitrile gloves** (not latex) and **safety glasses** whenever you
  handle resin, wet prints, the vat or the plate.
- Work in a **ventilated** room, and keep the printer's lid closed while printing.
- Keep resin, IPA (isopropyl alcohol) and wet prints away from children, pets,
  food and sunlight.
- Never pour liquid resin down a drain. Cure leftovers and wipes in sunlight or
  under a UV lamp until hard, then put them in the household rubbish (check local rules).
- IPA is flammable: no open flames nearby.

## Before the first print

1. **Temperature.** Resin prints best at about **20–30 °C** (room and resin). Cold
   resin is thick and under-cures, which is the most common cause of failed prints.
   Note the temperature on each calibration print: exposure depends on it.
2. **Shake the bottle** for a minute or two; pigments settle.
3. **Levelling and the plate.** Follow the manual for your printer. Check the
   plate is clean and dry, and tightened.
4. **The vat and film.** The release film must be clean, undamaged and free of
   cured bits. Never poke it with anything sharp.
5. **Fill the vat** to between the minimum and maximum marks. A calibration print
   uses about 3.4 ml; a full vat is more than enough.

## The calibration prints

1. Make them: `gooslicer calibrate` (or the **Calibration prints** button). That
   writes five files at different exposure times into `calibration/`.
2. Copy them to the USB stick: `gooslicer usb calibration/*.goo --eject`.
3. Print each one (about 15 minutes each). Write the temperature on a note.
4. Clean and cure them (below), then follow `calibration/README.txt`:
   pick the exposure where the thin pins stand, the narrow slots are open, edges are
   sharp and the label reads clearly. Put it in the resin profile as `exposure.normal_s`.
5. Later, with calipers: `gooslicer calibrate --square … --base … --bar …` gives
   the compensation settings.
6. Then the **feature test plate**: `gooslicer calibrate --test-plate` (about 30
   minutes, 6 ml) tests the values gooslicer had to guess: how loose the split
   pieces' pegs should be, how narrow the support tips, the thinnest lattice strut
   and the smallest readable text. Follow `calibration/README-test-plate.txt` and
   record what you found with `gooslicer log result last good --note "..."`.

   ![The test plate](images/test_plate.png)

## After each print

1. **Let it drip** over the vat for a minute.
2. **Take the plate off** and lay it on paper towel in a tray.
3. **Remove the print** with the plastic scraper; with a raft, slide the scraper
   under its sloped edge.
4. **Wash** in IPA, about 2–3 minutes in total (two baths, dirty then clean, is
   best; a wash station or a jar you shake works too). Water-washable resins wash
   in water instead; Elegoo Standard Grey needs IPA.
5. **Dry completely** (an hour, or a fan) before curing, or the surface turns white.
6. **Remove supports before curing**: they snap off cleanly while the resin is
   still slightly soft. Flush cutters help; wear glasses.
7. **Cure** under UV for a few minutes (a cure station, or sunlight), turning it
   over. More is not better: over-cured prints get brittle.

## When something goes wrong

| What you see | Likely cause | Try |
|---|---|---|
| Nothing on the plate, a sheet stuck to the film | Bottom layers under-cured, cold resin, plate not levelled or dirty | Warm the room/resin; check levelling; raise `exposure.bottom_s` by 20% |
| Print came off the plate partway | Bottom adhesion weak, or a big layer peeled it off | Same as above; check the **layer area** line in the slice summary for a big jump |
| Supports printed, model didn't | Supports too thin or too few for the model | Lower `--support-spacing`, raise `--tip-diameter` |
| Layer lines, layers split apart (delamination) | Under-exposure or peeling too fast | Raise `exposure.normal_s` by 10%; longer wait before exposure (`wait.after_retract_s`) |
| Soft, rubbery details; thin pins missing | Under-exposure | Raise `exposure.normal_s` |
| Holes too small, gaps closed, details fat | Over-exposure | Lower `exposure.normal_s`; then XY compensation |
| Base flares out | Elephant's foot (long bottom exposure) | `compensation.elephant_foot_mm` (from `gooslicer calibrate`), or a raft |
| Hollow print cracked, or leaks later | Trapped resin inside | Use drain holes (`--hollow` adds them); fix resin traps the checks report |
| Cup-shaped dents, holes in flat areas | Suction cups | Turn the model so cups don't face the film (`--orient`), or add a hole |
| Cured bits floating in the vat | A failed print | Stop. Filter the resin through a paint strainer, clean the film gently with the plastic scraper; many printers have a "clean vat" exposure for this |

Always clear failed bits out of the vat before the next print: printing onto a
cured lump can puncture the film or damage the screen.

## Keeping notes

Files copied with `gooslicer usb` (or `--to-usb`) are logged with their settings. After
each print, record how it went, with the temperature:

    gooslicer log result last good --temp 21 --note "pins down to 0.4 mm"

(or **How did it go?** in the window). `gooslicer log` lists the prints and sums up which
exposures worked for each resin. Supported prints carry a label on the raft (name,
exposure, date), so you can still tell them apart afterwards.

## Shrinkage (later, with calipers)

Resin shrinks a little as it cures. Measure the calibration part's base near its top edge
as well, and the square block's height, and add `--base-top` and `--height` to
`gooslicer calibrate`: it works out `shrink_xy_percent` and `shrink_z_percent`, and models
are then scaled up to make up for it.
