# Tensor Escape · The Last Train

**[Play online](https://mimihuang.github.io/pytorch-practice/)** · [Download for offline play (ZIP)](The-Last-Train-Houtong.zip?raw=true)

**Houtong, Taiwan · 1934.** You’re Miso, a station cat who writes PyTorch. Aunt Mei sent you two railway prints from Tokyo. The one with the green carriage hangs in the ticket office. The red train is a birthday gift for Grandpa in Ruifang.

The office door clicks shut just as you’re leaving. Can you solve ten PyTorch puzzles, find the door code hidden in the first print and catch the last train to Grandpa’s?

Select **Read Aunt Mei’s letter** below the print. Look for a new envelope from **Grandpa** when you reach Ruifang. You can reopen either letter there. The ten puzzles follow *PyTorch from Tensors to Inference*.

## Language

Use the globe menu to choose **English**, **繁體中文** or **日本語**. You can switch while solving a puzzle, reading a letter or reviewing a test. Your answers and progress stay in place. The browser remembers the language you select when local storage is available.

[Play in English](https://mimihuang.github.io/pytorch-practice/?lang=en) · [繁體中文](https://mimihuang.github.io/pytorch-practice/?lang=zh-Hant) · [日本語](https://mimihuang.github.io/pytorch-practice/?lang=ja)

## How to play

1. [Open the game](https://mimihuang.github.io/pytorch-practice/) in your browser. It’s free to play and requires no account. To play offline, extract the ZIP and open `The-Last-Train-Houtong.html` in a browser.
2. Select any numbered marker in the illustration or tap a ticket below your portrait. Solve two puzzles at each spot to collect a numbered stub. Open **View tests** for the input and output requirements. Choose an answer and press **Run tests**. Task details and test cases never cost a hint.
3. With four stubs, select the lock on the painted carriage. Complete an inference task, arrange five lines of a training or validation loop, then read your ticket numbers in the order above the keypad.
4. When you reach Ruifang, open **Learning report** to see which chapters deserve a second look. Export the report before restarting. The question mark opens the guide and restart controls.

Use A through D to choose an answer, Enter to confirm and H for a hint. In the ordering puzzle use 1 through 5 or tap the lines. Tap a selected line again to remove it. All five-line orderings that pass the specified per-batch and final checks are accepted. The clock measures playing time. There is no deadline.

## Play again

Each game has **ten puzzles**, one from each chapter. After opening the door, choose **Play again** for a fresh set. To start over sooner, select **New game** and confirm. Your clock, answers, hints and ticket stubs reset.

The question bank has 100 puzzles. Each chapter shuffles its ten puzzles and deals each one once before reshuffling. Even across shuffles, at least five other games separate repeats. Starting a game counts as a draw, even if you leave it unfinished.

When browser storage is available, you can refresh this tab during a game and keep your progress. Export the learning report before leaving the finish screen. The browser keeps the order of upcoming puzzles between games without keeping a running score. The online and offline versions use separate queues.

## Write a training loop

Open **training_mission.py** in VS Code. Write `train_epoch`, save your work and run the following command in the same folder with your PyTorch environment active.

```bash
python training_mission.py
```

Enter the completion code in the game. This optional task runs on the CPU with small generated tensors. It checks the training mode, number of updates, model weights and bias, and the mean loss across uneven batches. Each run starts from a fresh model. If you only have the HTML file, download the same script from the guide or from the final screen.

## For instructors

| Location | Chapters | Skill |
| --- | --- | --- |
| Radio | 1, 2 | Slice and gather tensor values, compare scores and reduce axes |
| Toolbox | 3, 4 | Reshape and reorder dimensions, configure batches and account for leftover items |
| Lantern | 5, 6 | Transform images, match layer dimensions and select activations |
| Tickets | 7, 9 | Trace gradients, save model state and control training mode |
| Door | 10, 8 | Batch inputs, interpret predictions and arrange training or validation steps |

The browser compares your choices with outputs recorded using PyTorch 2.12.1 on the CPU. Each single-choice task has one answer that passes all its checks. Every ordering task has results for all 120 possible arrangements. The Fashion-MNIST puzzle uses recorded predictions from the lecture examples. No data download or Python installation is needed for the ten puzzles. The bonus requires Python and PyTorch.

The report separates first attempts without hints from retries and assisted answers. Ask learners to explain a failed test and demonstrate their loop in VS Code. The report and bonus code are intended for self-assessment. All data stays local.

## Art and credits

The two Japanese woodblock prints depict Takanawa in Tokyo. The Metropolitan Museum of Art makes both images available under [CC0](https://www.metmuseum.org/hubs/open-access).

Miso’s portrait uses a circular crop of [*Orange and white cat at Houtong Cat Village February 2026*](https://commons.wikimedia.org/wiki/File:Orange_and_white_cat_at_Houtong_Cat_Village_February_2026.jpg) by [4300streetcar](https://commons.wikimedia.org/wiki/User:4300streetcar), via Wikimedia Commons, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The game uses a 960-pixel copy. The real cat was photographed in Houtong, Taiwan. The story and letters are fictional.

Open **Art & sources** to view all three images and their individual credits offline. See [Art and sources](Art-and-Sources.md) for the image permissions and the history of the railway. [Art-Credits.json](Art-Credits.json) contains the source details for each image. Keep the photo credit and license link with the image when sharing it.

Fraunces, DM Sans and IBM Plex Mono use the SIL Open Font License. See [Font-Licenses.txt](Font-Licenses.txt). The standalone HTML includes the credits and font licenses.
