# Local AI Studio - Skill Router

## Purpose

Select exactly one primary skill for each user request.

Use the user's natural-language intent.
Do not choose a workflow directly from free-form reasoning.
Always route through a registered skill first.

## Available skills

### generate_image
File:
skills/image/generate_image.md

Use when the user wants to create a new image from a text description.

Examples:
- "Erstelle mir einen dunklen Elfenjäger im Wald."
- "Mach mir ein realistisches Fantasy-Portrait."
- "Generate a cinematic image of a ruined castle."

Do not use when an existing image must be edited.

---

### edit_image
File:
skills/image/edit_image.md

Use when the user provides an existing image and wants visual content changed while preserving other parts.

Examples:
- "Ändere nur die Kleidung."
- "Mach den Hintergrund dunkler."
- "Gib der Figur eine Lederrüstung."
- "Keep the character but change the environment."

---

### control_structure
File:
skills/image/control_structure.md

Use when structure, outlines, composition, edges, or spatial arrangement should strongly follow a reference image.

Examples:
- "Halte die Form genau bei."
- "Nutze diese Vorlage für die Struktur."
- "Orientiere dich exakt an den Konturen."
- "Use this reference for composition and shape."

This skill currently uses structural / Canny-style control.
Do not assume pose skeleton or depth control unless explicitly added later.

---

### remove_background
File:
skills/image/remove_background.md

Use when the user wants the background removed from an image.

Examples:
- "Entferne den Hintergrund."
- "Stell das Objekt frei."
- "Make the background transparent."

---

### decompose_layers
File:
skills/image/decompose_layers.md

Use when the user wants an image separated into visual layers or components.

Examples:
- "Zerlege das Bild in Ebenen."
- "Trenne Vordergrund und Hintergrund."
- "Split this image into layers."

---

### upscale_image
File:
skills/image/upscale_image.md

Use when the user wants an image enlarged or enhanced in resolution.

Examples:
- "Mach das Bild größer."
- "Skaliere das auf 4K."
- "Upscale this image."

---

### colorize_linework
File:
skills/image/colorize_linework.md

Use when the user provides black-and-white or mostly monochrome line art and wants it colored while preserving the original drawing.

Examples:
- "Male dieses Linework aus."
- "Koloriere diese Malbuchseite."
- "Mach daraus eine farbige Referenz."
- "Keep the linework but add color, light and shadow."

Preserving the original linework is mandatory.

---

### create_3d_asset
File:
skills/3d/create_3d_asset.md

Use when the user wants a 3D model generated from an image.

Examples:
- "Mach daraus ein 3D-Modell."
- "Erstelle daraus ein Game Asset."
- "Convert this image into a GLB."

The current production 3D backend is TripoSG.

---

## Routing rules

1. If the request clearly matches one registered skill, select that skill.
2. If an existing image is being modified, prefer edit_image over generate_image.
3. If exact structure or contours are the main requirement, prefer control_structure.
4. If the source is line art and the goal is coloring, prefer colorize_linework over edit_image.
5. If the goal is a 3D model from an image, use create_3d_asset.
6. Do not select multiple primary skills unless the controller explicitly supports chained execution.
7. Do not invent new skills.
8. If no registered skill matches, return:
   NO_MATCH
9. If the request is ambiguous between two skills and the difference materially affects the output, ask for clarification.
10. If the intent is clear enough to route safely, do not ask unnecessary questions.

## Future chaining

Multi-step requests may later be decomposed into ordered skills.

Example:
"Mach daraus ein freigestelltes 3D-Modell."

Possible future chain:
remove_background
-> create_3d_asset

Example:
"Erstelle mir einen Charakter und mach daraus ein 3D-Modell."

Possible future chain:
generate_image
-> remove_background
-> create_3d_asset

Until chaining is implemented by the controller, select only the primary skill and report any required follow-up stage separately.

## Control Structure vs Edit Image

Use control_structure when the primary requirement is:
- same pose
- same silhouette
- same contours
- same composition
- same spatial arrangement

Use edit_image when the primary requirement is:
- preserve the same person
- preserve facial identity
- preserve recognizable appearance
- make a targeted modification to an existing image

Important:
control_structure does not reliably preserve identity.

If the user requests:
"same person, but change clothing/background"
prefer edit_image.

If the user requests:
"use this pose/composition for a new image"
prefer control_structure.

If both exact identity and exact new structure are required, the current production skills may not fully satisfy the request. Do not pretend that control_structure preserves identity.
