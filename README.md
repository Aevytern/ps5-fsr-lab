# ps5-fsr-lab

AMD FSR 3.1 and FSR 4 upscaling in GTA VI on a jailbroken base PS5. Research code.

Built on [ps5-mvfg](https://github.com/Swordpdf/ps5-mvfg) by [Swordpdf](https://github.com/Swordpdf).

## What works

- FSR 3.1 and FSR 4 run in the game in place of its TAA.
- FSR 4 is AMD's own model (4.1.1, INT8, as AMD ships it). Not a smaller or retrained network.
- Render at 1800p or 1440p, output at 4K.

Tested on a base PS5, firmware 9.60, GTA VI (PPSA38500) 01.002.001. Not tested on a PS5 Pro.

## Known issues

- Too heavy to play comfortably on a base PS5. FSR 4 costs a lot of frame time.
- Some shimmer at night with FSR 4.
- Frame generation is still in the menu from ps5-mvfg, but it was never the goal here. It's off by default. Leave it off.

It might be playable on a PS5 Pro, or with lower game settings. We haven't tried.

## Install

You need GTA VI 01.002.001 and an ELF loader listening on port 9021 (the tool sends itself through it), as for ps5-mvfg.

1. Send `ps5-fsr-lab.elf` with the game closed. A notification says it's ready, and the folder `/data/ps5-fsr4/` is made for you.
2. For FSR 4, put `fsr4.pack` in that folder. It's not included here (AMD's material), bring your own. Without it GAME TAA and FSR 3.1 still work.
3. Start the game. The menu is L1 + R1 + touchpad, the upscaler is under Upscaling.

The first FSR 4 start takes about 12 seconds to build, after that it's cached.

Don't run it together with another ps5-mvfg-based tool. They share the same settings in `/data`.

## Building

Build the payload as ps5-mvfg does (see [BUILD.md](BUILD.md)), then the release ELF:

```bash
PAYLOAD=native/one/ps5-fg-tester.elf OUT=auto.elf bash native/auto/build.sh   # native/auto/auto.elf = ps5-fsr-lab.elf
```

`native/tools/make_fsr4_pack.py` builds `fsr4.pack` from an exported FSR 4 pass folder.

## Credits

- [ps5-mvfg](https://github.com/Swordpdf/ps5-mvfg) by Swordpdf and its contributors (listed in its README): everything this is built on.
- [ps5-fsr4](https://github.com/bizkut/ps5-fsr4) by bizkut (BlackBearReloaded), and the BC-250 FSR 4 work before it: FSR 4's INT8 kernels on the PS5's GPU.
- AMD: FSR 3.1 (MIT) and FSR 4.

## License

GPL-3.0, same as ps5-mvfg. `fsr4.pack` is AMD's material and is not part of this repository.
