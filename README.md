# MTG Recognition

Take a photo of your Magic: The Gathering cards and find each card's exact printing: the set, collector number and art, not just the name. This repo is a prototype of the recognition engine, with a simple web app on top to try it: it runs on your own computer from one Docker command and handles several cards in one photo.

![Uploading a photo of four cards and browsing each card's matched printing](docs/assets/demo.gif)

- **Every printing.** All 115,000+ printings, double-faced cards included.
- **Several cards per photo.** Each card in the photo is found and recognised on its own.
- **Runs locally.** Your photos are recognised on your computer and never uploaded; only the card pictures in the results are loaded from Scryfall.
- **One command.** Only Docker is needed; the image runs on `linux/amd64` and `linux/arm64`.

## Run it

1. Install Docker: [Docker Desktop](https://docs.docker.com/desktop/) on Windows and macOS, [Docker Engine](https://docs.docker.com/engine/install/) on Linux.
2. Run:

   ```bash
   docker run --rm -p 8501:8501 ghcr.io/raadon96/mtg-recognition:latest
   ```

3. Open <http://localhost:8501>.

- The first run downloads the image: about 450 MB, or 410 MB on `linux/arm64`.
- To keep one version, replace `latest` with a release number such as `0.11.0` (see [Releases](https://github.com/raadon96/MTG-Recognition/releases)).
- To stop it, press `Ctrl+C` in the terminal.
- To use more CPU threads, add `-e THREAD_COUNT=8` before the image name (the default is 4).

## New sets

Each release knows the sets that were out when it was built. Cards from newer sets aren't recognised until a later release, which you get by pulling the image again:

```bash
docker pull ghcr.io/raadon96/mtg-recognition:latest
```

## Contributing

To work on the code, run the benchmark or build the image yourself, see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Copyright (C) 2026 raadon96

MTG Recognition is licensed under [AGPL-3.0-only](LICENSE).

The image ships these models; [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) holds their full notices.

| Model | Used for | License |
|---|---|---|
| YOLOE-11s | Finding the cards in a photo | AGPL-3.0 |
| silueta | Finding the cards when the other ways find none | Taken as Apache-2.0; its source states none |
| PP-OCRv5_mobile_det | Finding the text on a card | Apache-2.0 |
| PP-OCRv6_tiny_rec | Reading the text on a card | Apache-2.0 |

Card data from [MTGJSON](https://mtgjson.com) (MIT).

Reference images and links from [Scryfall](https://scryfall.com); not produced by or endorsed by Scryfall.

MTG-Recognition is unofficial Fan Content permitted under the Fan Content Policy. Not approved/endorsed by Wizards. Portions of the materials used are property of Wizards of the Coast. ©Wizards of the Coast LLC.

The app is free and stays free.
