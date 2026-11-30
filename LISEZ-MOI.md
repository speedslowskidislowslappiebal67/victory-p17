# VIctory, version locale « P17 » (partage privé)

Version modifiée de [VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA), lui-même issu de VIctory.
Licence : **GPL-3.0** (fichier `LICENSE`). Les auteurs d'origine sont crédités dans `README.md` et dans l'historique
des commits. Les modifications locales datent de novembre 2026.

**Aucun fichier du jeu n'est fourni.** Il faut ta propre copie légitime. Rien ici ne déchiffre quoi que ce soit.

## Ce que P17 change (d'après les essais sur un seul PC)

- Carrés pâles du ciel et taches pâles des cinématiques corrigés sur les scènes testées.
- Eau turquoise sans les rectangles sombres sur les plans comparés.
- Voix au téléphone, textures plus rapides, moins de zones et de personnages noirs.
- Nuit un peu plus claire.

## Mesuré sur le PC d'origine

Ryzen 5 5600, RTX 4060 8 Go, 16 Go de RAM, sans DLSS : environ 12 images/s au bar la nuit, 9 à 13 en ville,
17 en bateau. Un essai de 45 minutes sans plantage. **Rien n'est garanti sur un autre PC.**

Défauts connus : lampadaires qui éclairent mal le sol, tache noire dans une mare, ombres intérieures sombres.

## Compiler

Il faut Windows 11, une carte avec mesh shaders, [Rust](https://rustup.rs) et les Visual Studio Build Tools
(C++). La version de Rust est fixée par `rust-toolchain.toml`.

    cargo build --release --locked -p victory

## Jouer

Glisse le dossier de ton jeu (celui qui contient `game_scarlett_master.exe`) sur `JOUER_P17.cmd`.
La première partie prépare les shaders au fur et à mesure : attends-toi à des saccades.
Sauvegarde tes parties (`%LOCALAPPDATA%\victory`) avant d'essayer.

`JOUER_P17.cmd` et ce fichier ont été écrits pour ce partage : ils n'ont pas été testés depuis cette copie.
