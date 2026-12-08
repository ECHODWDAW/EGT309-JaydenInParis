# X-PHY Guide Generator — Setup Guide

This adds a second feature (PDF guide generation) to your existing Apps Script
project, alongside the email agent. It does not modify any existing file.

## Files to add

Add these as NEW files in the same Apps Script project as your email agent
(Code.gs etc.):

1. `GuideGenerator.gs` — main logic (product line discovery, screenshot
   scanning, Claude suggestion calls, PDF dispatch)
2. `GuideGenerator_LightTemplate.gs` — Light/white template PDF builder
3. `GuideGenerator_DarkTemplate.gs` — Dark/black template PDF builder
4. `GuideGenerator.html` — the web app UI

In the Apps Script editor: **+ (Add a file) → Script** for the three `.gs`
files, and **+ (Add a file) → HTML** for `GuideGenerator.html` (name it
exactly `GuideGenerator` — Apps Script appends `.html` automatically).

## One-time setup steps

### 1. Enable the Drive API advanced service (required for the Dark template)

The Dark template converts HTML to PDF via `Drive.Files.create()`, which
needs the Drive API enabled as an Advanced Google Service:

1. In the Apps Script editor, click **Services** (the `+` next to it in the
   left sidebar).
2. Find **Drive API**, click **Add**.
3. Confirm it shows up as `Drive` in your services list.

This also needs to be enabled in the linked Google Cloud project (Apps
Script will prompt you with a link to do this automatically the first time
you run a function that uses it, if it's not already on).

### 2. Confirm your existing config is already set

This reuses your existing setup — no new properties needed, as long as
you've already run these once for the email agent:

```js
setClaudeApiKey_("sk-ant-...");
setDocumentInventorySpreadsheetId_("YOUR_INVENTORY_SHEET_ID");
```

### 3. (Optional) Add your logo file ID

Open `GuideGenerator.gs` and find:

```js
LOGO_DRIVE_FILE_ID: "", // Optional: Drive file ID of the X-PHY logo PNG.
```

If you want the real X-PHY logo image instead of a text wordmark on the
cover page, upload a transparent-background PNG of the logo to Drive, copy
its file ID from the share link, and paste it in here. Leave blank to use
the text-based wordmark fallback (already styled to match your brand).

### 4. Deploy as a Web App

1. Click **Deploy → New deployment**.
2. Type: **Web app**.
3. Execute as: **Me** (so it runs with your Drive/Sheets/Claude access).
4. Who has access: **Anyone within X-PHY** (or "Anyone with the link" if
   your Workspace doesn't support domain restriction) — adjust to your
   team's security preference.
5. Click **Deploy**, copy the Web App URL.
6. Share that URL with whoever needs to generate guides.

Re-deploy (Manage deployments → Edit → New version) any time you update
these files, since Apps Script web app URLs are pinned to a specific
deployed version.

## How to use it (the actual workflow)

### Step A — Upload screenshots to Drive

Create a folder in Drive named exactly:

```
{ProductLineSlug}_Guide_SS
```

Where `{ProductLineSlug}` is a short code for the product line. The script
auto-recognizes these slugs out of the box:

| Product line (as it appears in Inventory)         | Expected folder name        |
|-----------------------------------------------------|------------------------------|
| Endpoint Solution (Deepfake Detector)               | `DeepfakeDetector_Guide_SS`  |
| Endpoint Solution (SSD)                              | `SecureSSD_Guide_SS`         |
| Guard PC Application                                 | `GuardPC_Guide_SS`           |
| Management Console                                   | `ManagementConsole_Guide_SS` |
| Server Defender                                       | `ServerDefender_Guide_SS`    |
| Static Security                                       | `StaticSecurity_Guide_SS`    |

Any product line NOT in this list still works — the script falls back to a
generic slug built from the product line's own name (e.g. "New Widget Line"
→ `NewWidgetLine_Guide_SS`). If the auto-generated slug doesn't match what
you expected, check the error message shown in the web app after a scan —
it tells you exactly which folder name it looked for.

Inside that folder, name your files like this:

- **Cover images** (optional, can have several, stacked top to bottom):
  `{Slug}_Cover_p1.png`, `{Slug}_Cover_p2.png`, `{Slug}_Cover_p3.png`, ...
- **Step screenshots** (one or more pictures per step):
  `{Slug}_Step1_p1.png`, `{Slug}_Step1_p2.png`, `{Slug}_Step2_p1.png`, ...

Supported image types: PNG, JPEG, GIF, WEBP. Any file in the folder that
doesn't match this naming pattern is ignored (and flagged in the UI so you
know it was skipped, rather than silently dropped).

### Step B — Use the web app

1. Open the deployed Web App URL.
2. Pick the product line from the dropdown (live from your Inventory tab).
3. Pick Light or Dark template style.
4. Click **Scan screenshots** — it reads the matching `_Guide_SS` folder and
   shows you the cover images plus every step it found, in order.
5. For each step: either type the instruction text yourself, or click
   **Generate suggestion** to have Claude draft one sentence/paragraph
   (grounded in that product's `AI_KB` entries where available). Edit
   freely afterward — there's no back-and-forth chat, just one suggestion
   per click, by design, since speed mattered more than a long dialogue.
6. Click **Generate PDF**. The finished file is saved into a Drive folder
   called **"X-PHY Generated Guides"** and a direct link appears in the UI.

## Notes on the two templates

- **Light template** (`GuideGenerator_LightTemplate.gs`) is built natively
  with `DocumentApp`, matching the white "Guard PC Application Guide /
  Quick Start Guide" house style. It's also the simpler, faster path.
- **Dark template** (`GuideGenerator_DarkTemplate.gs`) is built as raw
  HTML/CSS with a true black page background, then converted to PDF via
  the Drive API (`Drive.Files.create` → export as PDF), matching the
  "Deepfake Detector" house style. This path is why the Drive API advanced
  service needs to be enabled.

Both paths clean up their intermediate temp files (Google Docs created
during conversion) automatically, leaving only the final PDF behind.

## Known limitations / things to extend later

- Page numbers in the Light template aren't auto-inserted (Apps Script's
  `DocumentApp` footer API doesn't expose page-number tokens directly).
  You can add them manually after opening the generated PDF's source Doc,
  if needed — or this can be scripted around later by inserting fixed text
  per page break if you want true sequential numbers baked in.
- Table of contents, appendix sections, and certification pages (seen in
  the full Deepfake Detector / Guard PC guides) are not yet auto-generated
  — this first version focuses purely on the cover + numbered step pages,
  per the agreed scope. These can be added as additional optional sections
  later if useful.
- The product-line-to-slug mapping is a small hardcoded table with a
  generic fallback. If a new product line's auto-generated slug doesn't
  match your folder naming preference, just rename the Drive folder to
  match what the error message reports, or extend the `known` map in
  `gg_slugForProductLine_()`.
