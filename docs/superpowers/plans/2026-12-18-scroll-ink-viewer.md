# scrollkit — przeglądarka segmentów i etykietowanie tuszu: plan budowy

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Narzędzie w przeglądarce, które strumieniuje segmenty zwojów z publicznego S3 (≤10 GB cache), pokazuje gotowe predykcje tuszu, pozwala malować etykiety „tusz / nie tusz” i eksportuje je w oficjalnym formacie challenge'u — gotowe na Progress Prize 31.12.2026.

**Architecture:** Rdzeń to biblioteka Pythona `scrollkit` (katalog, odczyt wolumenów przez zarr z dyskowym cache LRU, predykcje, etykiety, eksport). Cienki serwer FastAPI wystawia kafelki obrazu i API etykiet. Interfejs: TypeScript + OpenSeadragon, zbudowany statycznie do pakietu Pythona. Ten sam pakiet działa lokalnie, w Colab i na VM.

**Tech Stack:** Python ≥3.11, zarr ≥3.0.8 (czyta v2 i v3+sharding), s3fs (anon), numpy, tifffile, Pillow, FastAPI + uvicorn, pytest; TypeScript + Vite + OpenSeadragon 5 (tylko do zbudowania `static/`).

**Spec:** `docs/superpowers/specs/2026-12-17-scroll-ink-viewer-design.md`

## Global Constraints

- Bucket: `vesuvius-challenge-open-data`, region `us-east-1`, dostęp anonimowy (`s3fs.S3FileSystem(anon=True)`).
- Układ segmentu: `{SCROLL}/segments/{SEGMENT}/surface-volumes/{VOLUME}.zarr`, `.../ink-detection/*.tif`, `.../ink-labels/{RES}-volume-{ID}/{YYYYMMDD}/{inklabels,supervision}.zarr`, `.../mesh/*.tifxyz/`.
- Wolumen powierzchni: osie (z, y, x), uint8, poziomy `0..5` (każdy kolejny ×2 w y,x; z bez zmian). Brakujące chunki = `fill_value` 0.
- Cache na dysku: domyślnie **10 GB** (`10 * 1024**3` bajtów), konfigurowalny, eviction LRU.
- Etykiety: wartości 255 = tak, 0 = nie. Klucz: (scroll, segment, volume). Siatka pikseli poziomu 0 wolumenu.
- Eksport oficjalny: OME-Zarr 0.5, zarr v3, uint8, shard (chunk wewnętrzny 512×512, blosc zstd clevel 3 bitshuffle), poziomy 0–5, `dimension_names ["y","x"]`.
- Eksport PNG (Grand Prize): tylko gdy `H*W ≤ 400_000_000`, inaczej błąd z komunikatem.
- Instalacja: jedno `pip install` bez Node.js (zbudowany frontend w `src/scrollkit/static/` jest commitowany).
- Licencja MIT. Segmenty testowe: demo `PHerc0172/20250917143559-w062_20250917143559205_flatboi` (wolumen `7.91um-53keV-volume-20241024131838`), weryfikacja `PHerc1667/20240304141531-w013_20240304141531_flatboi` (wolumen `2.399um-0.22m-78keV-volume-20251217075048`, oficjalne etykiety `20260918`).
- Kafelek: 256×256 px *(decyzja budowniczego zapisana tu, żeby frontend i backend się zgadzały)*.

## Review Focus

1. **Brakujące chunki w zarr** (rzadkie segmenty) — kafelek ma się wyrenderować jako czarny, nie jako błąd 500. → test w Task 4.
2. **Kafelki na krawędzi obrazu** (wymiar nie jest wielokrotnością 256) — zwracany kafelek ma zawsze 256×256, poza obrazem wypełniony zerem/przezroczysty. → testy w Task 4, 5, 6.
3. **Przekroczenie limitu cache w trakcie sesji i równoległe żądania kafelków** — rozmiar na dysku nigdy trwale nie przekracza limitu, równoległe zapisy nie psują wpisów. → test w Task 2.
4. **Predykcja o innym rozmiarze niż wolumen** (inna rozdzielczość lub ds8) — nakładka ma być wyskalowana do siatki wolumenu, nie rozjechana. → test w Task 5.
5. **Bardzo duży segment (41600×79600)** — eksport oficjalny nie ładuje całej maski do RAM; eksport PNG odmawia z czytelnym komunikatem. → testy w Task 7.

---

### Task 1: Szkielet projektu i konfiguracja

**Files:**
- Create: `pyproject.toml`, `LICENSE` (MIT), `.gitignore`, `src/scrollkit/__init__.py`, `src/scrollkit/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `@dataclass Settings(cache_dir: Path, cache_limit_bytes: int = 10*1024**3, labels_dir: Path, bucket: str = "vesuvius-challenge-open-data")`; `Settings.default() -> Settings` (cache `~/.scrollkit/cache`, labels `~/.scrollkit/labels`; nadpisywane zmiennymi `SCROLLKIT_CACHE_DIR`, `SCROLLKIT_CACHE_GB`, `SCROLLKIT_LABELS_DIR`).

- [ ] **Step 1:** `git init`; `pyproject.toml` (hatchling, src layout, extras `dev = [pytest, httpx]`, entry point `scrollkit = "scrollkit.cli:main"`, `static/**` w pakiecie, marker pytest `online`, domyślnie `-m "not online"`).
- [ ] **Step 2: Failing test** `test_default_limit_is_10gb` (`Settings.default().cache_limit_bytes == 10*1024**3`) i `test_env_override` (monkeypatch `SCROLLKIT_CACHE_GB=2` → `2*1024**3`; `SCROLLKIT_LABELS_DIR=tmp` → `labels_dir == Path(tmp)`).
- [ ] **Step 3:** `pip install -e .[dev]`; `pytest tests/test_config.py -v` → FAIL (brak modułu).
- [ ] **Step 4:** Zaimplementuj `Settings`.
- [ ] **Step 5:** `pytest tests/test_config.py -v` → PASS.
- [ ] **Step 6: Commit** `git add -A && git commit -m "scaffold scrollkit package and settings"`

### Task 2: Dyskowy cache LRU i store zarr z cache

**Files:**
- Create: `src/scrollkit/cache.py`
- Test: `tests/test_cache.py`

**Interfaces:**
- Produces:
  - `class DiskLRU(root: Path, limit_bytes: int)`: `get(key: str) -> bytes | None`, `put(key: str, data: bytes) -> None`, `used_bytes() -> int`, `limit_bytes: int`. Indeks w SQLite (`root/index.sqlite`: key, file, size, last_access), pliki w `root/blobs/`. Bezpieczny wątkowo (jedno `threading.Lock` + SQLite `check_same_thread=False`).
  - `class CachingStore(zarr.storage.WrapperStore)`: `__init__(store, cache: DiskLRU, prefix: str)`; nadpisuje `get(key, prototype, byte_range=None)` — klucz cache `f"{prefix}/{key}|{byte_range}"`; trafienie zwraca bufor bez sieci.
  - `def open_remote_store(settings: Settings, path: str) -> CachingStore` — `FsspecStore(s3fs anon, path=f"{bucket}/{path}", read_only=True)` owinięty w `CachingStore`. Jeden współdzielony `DiskLRU` na proces (`get_cache(settings)`).

- [ ] **Step 1: Failing tests:**
  - `test_put_get_roundtrip`
  - `test_evicts_least_recently_used`: limit 300 B, put a,b,c po 100 B, `get(a)`, put d (100 B) → `get(b) is None`, `get(a) is not None`, `used_bytes() <= 300`.
  - `test_item_larger_than_limit_not_stored`: put 400 B przy limicie 300 → `get` zwraca None, `used_bytes()==0`.
  - `test_concurrent_puts_stay_under_limit`: 8 wątków × 50 put po 64 B, limit 1000 → `used_bytes() <= 1000` i każdy zwrócony blob ma poprawną zawartość.
  - `test_persists_across_instances`: nowy `DiskLRU` na tym samym root widzi wpis.
  - `test_caching_store_hits_cache`: lokalny `LocalStore` z tablicą zarr owinięty w `CachingStore` z licznikiem wywołań `get` na wewnętrznym store; dwa odczyty tej samej tablicy → wewnętrzny `get` dla chunków wywołany raz.
- [ ] **Step 2:** `pytest tests/test_cache.py -v` → FAIL.
- [ ] **Step 3:** Zaimplementuj `DiskLRU`, `CachingStore`, `open_remote_store`, `get_cache`. Zapis bloba: najpierw plik tymczasowy, potem `os.replace` (atomowo).
- [ ] **Step 4:** `pytest tests/test_cache.py -v` → PASS.
- [ ] **Step 5: Commit** `"disk LRU cache and caching zarr store"`

### Task 3: Katalog zwojów i segmentów

**Files:**
- Create: `src/scrollkit/catalog.py`
- Test: `tests/test_catalog.py`, `tests/test_online.py` (nowy plik, testy `@pytest.mark.online`)

**Interfaces:**
- Consumes: `Settings`.
- Produces:
  - `@dataclass VolumeInfo(name: str, path: str)` (name bez `.zarr`)
  - `@dataclass PredictionInfo(name: str, path: str, volume_hint: str | None)` — `volume_hint` = fragment `volume-<ID>` wyciągnięty z nazwy pliku, jeśli pasuje do któregoś wolumenu.
  - `@dataclass SegmentInfo(scroll: str, segment: str, volumes: list[VolumeInfo], predictions: list[PredictionInfo], meshes: list[str])`
  - `class Catalog(fs, settings)`: `list_scrolls() -> list[str]` (bez prefiksów zaczynających się od `_` oraz `metadata`, `cass94snumero`), `list_segments(scroll) -> list[str]`, `describe(scroll, segment) -> SegmentInfo` (tylko `*.tif` bezpośrednio w `ink-detection/`; tylko `*.zarr` w `surface-volumes/`). Wyniki listowań cache'owane w pamięci na 10 min.

  - `def load_tifxyz(fs, path: str) -> Tifxyz` gdzie `@dataclass Tifxyz(x: np.ndarray, y: np.ndarray, z: np.ndarray, meta: dict)` — czyta `meta.json`, `x.tif`, `y.tif`, `z.tif` (spec §6: w grudniu tylko odczyt, użycie w styczniu).

- [ ] **Step 1: Failing test** `test_load_tifxyz` (memory fs z małymi `x/y/z.tif` 4×5 float32 i `meta.json` z `"format": "tifxyz"` → kształty 4×5, `meta["format"]=="tifxyz"`); `test_describe_segment` na `fsspec` `memory://` z odtworzonym układem PHerc0172 (2 wolumeny, 4 predykcje `.tif` + 4 `downsampled/*.jpg`, 3 meshe) → 2 `VolumeInfo`, 4 `PredictionInfo` (jpg pominięte), `volume_hint` predykcji `...volume-20241024131838...` == `"7.91um-53keV-volume-20241024131838"`; `test_list_scrolls_skips_internal` (`_apps`, `metadata` pominięte).
- [ ] **Step 2:** pytest → FAIL.
- [ ] **Step 3:** Zaimplementuj `Catalog` (fs wstrzykiwany; domyślnie `s3fs.S3FileSystem(anon=True)`).
- [ ] **Step 4:** pytest → PASS.
- [ ] **Step 5: Online test** `test_online_catalog_demo_segment`: `describe("PHerc0172", <demo>)` zawiera wolumen `7.91um-53keV-volume-20241024131838` i ≥1 predykcję. `pytest -m online tests/test_online.py -v` → PASS.
- [ ] **Step 6: Commit** `"segment catalog over public bucket"`

### Task 4: Odczyt wolumenu i renderowanie kafelków

**Files:**
- Create: `src/scrollkit/volume.py`, `src/scrollkit/imaging.py`
- Test: `tests/test_volume.py`, `tests/conftest.py` (fixture'y: lokalny zarr v2 bez kompresji `shape (33, 600, 700)` chunk `(33,128,128)` z poziomami 0–2 i celowo pominiętymi chunkami; lokalny zarr v3 z shardami `shape (16, 600, 700)`)

**Interfaces:**
- Consumes: `open_remote_store`, `VolumeInfo`.
- Produces:
  - `class SurfaceVolume`: `@classmethod open(store) -> SurfaceVolume`; `levels: list[tuple[int,int,int]]` (shape z,y,x na poziom); `depth: int`; `read(level, z: slice, y: slice, x: slice) -> np.ndarray` (uint8, przycięte do granic, poza = 0).
  - `def render_tile(vol, level: int, ty: int, tx: int, layer: int, mode: Literal["single","max","mean"], radius: int, lo: int, hi: int) -> np.ndarray` — 256×256 uint8; warstwy `[layer-radius, layer+radius]` przycięte do `[0, depth-1]`; okno kontrastu: `clip((v-lo)/(hi-lo),0,1)*255`.
  - `def encode_webp(a: np.ndarray) -> bytes`, `def encode_png_rgba(a: np.ndarray) -> bytes` w `imaging.py`.
  - Błędy wejścia: `ValueError` dla `level` spoza zakresu, `layer` spoza `[0, depth-1]`, `lo >= hi`.

- [ ] **Step 1: Failing tests:**
  - `test_levels_from_fixture` (3 poziomy, shapes `(33,600,700)`, `(33,300,350)`, `(33,150,175)`).
  - `test_missing_chunk_renders_zero` (kafelek nad pominiętym chunkiem → wszystkie 0, bez wyjątku).
  - `test_edge_tile_is_padded` (kafelek `ty=2, tx=2` poziomu 0 ma kształt 256×256; piksele poza `600×700` == 0).
  - `test_max_mode` (fixture z jasną warstwą 10: `layer=12, radius=2, mode="max"` daje jasny piksel; `mode="single"` nie).
  - `test_contrast_window` (`lo=100, hi=200`: 100→0, 150→127/128, 200→255).
  - `test_v3_sharded_reads` (ten sam kafelek z fixture v3 zgodny z danymi źródłowymi).
  - `test_invalid_layer_raises`.
- [ ] **Step 2:** pytest → FAIL.
- [ ] **Step 3:** Zaimplementuj (otwieranie grupy przez `zarr.open_group(store, mode="r")`, poziomy z kluczy `"0".."5"` istniejących w grupie).
- [ ] **Step 4:** pytest → PASS.
- [ ] **Step 5: Online test** `test_online_demo_tile`: kafelek poziomu 3 ze środka demo-wolumenu ma niezerowe piksele; drugi odczyt nie zwiększa `used_bytes()`.
- [ ] **Step 6: Commit** `"surface volume reading and tile rendering"`

### Task 5: Nakładka z gotowych predykcji

**Files:**
- Create: `src/scrollkit/predictions.py`
- Test: `tests/test_predictions.py`

**Interfaces:**
- Consumes: `DiskLRU` (katalog cache), `PredictionInfo`, `SurfaceVolume.levels`.
- Produces: `class PredictionOverlay`: `@classmethod load(fs, settings, pred: PredictionInfo, target_shape: tuple[int,int]) -> PredictionOverlay` — przy pierwszym użyciu pobiera TIFF do `cache_dir/predictions/<nazwa>.tif`, konwertuje na lokalny zarr `cache_dir/predictions/<nazwa>.zarr` z piramidą do poziomu 5 (średnia 2×2), wliczany do `used_bytes()` przez rejestrację rozmiaru w `DiskLRU` (`register_external(key, path, size)` — dodaj tę metodę do `DiskLRU` w tym tasku, z testem eviction usuwającym ten katalog). `tile(level, ty, tx) -> np.ndarray` (256×256 uint8) w siatce `target_shape`: jeśli kształt predykcji ≠ `target_shape`, skala = `pred_shape / target_shape` (osobno dla y i x), próbkowanie najbliższym sąsiadem.
  - `def colorize(p: np.ndarray, threshold: int) -> np.ndarray` RGBA: alfa 0 poniżej progu, powyżej kolor `(255, 200, 0)` z alfą = p.

- [ ] **Step 1: Failing tests:** `test_same_shape_tile_matches_source`; `test_half_resolution_prediction_is_scaled` (predykcja 300×350 dla celu 600×700: piksel celu (400, 500) ma wartość źródła (200, 250)); `test_edge_tile_padded_transparent`; `test_colorize_threshold`; `test_overlay_counted_in_cache_and_evicted`.
- [ ] **Step 2:** pytest → FAIL.
- [ ] **Step 3:** Zaimplementuj (tifffile; konwersja paskami po 4096 wierszy, żeby nie trzymać całego TIFF-a w RAM, jeśli plik jest kafelkowany/paskowany — `tifffile.TiffFile(...).pages[0].asarray(out='memmap')` jako fallback).
- [ ] **Step 4:** pytest → PASS.
- [ ] **Step 5: Online test** `test_online_demo_prediction_aligned`: dla demo, predykcja z `volume_hint` = demo-wolumen ładuje się; `target_shape` = poziom 0 wolumenu; kafelek poziomu 4 ma niezerowe piksele.
- [ ] **Step 6: Commit** `"prediction overlay from published ink-detection TIFFs"`

### Task 6: Magazyn etykiet (malowanie, cofanie, trwałość)

**Files:**
- Create: `src/scrollkit/labels.py`
- Test: `tests/test_labels.py`

**Interfaces:**
- Consumes: `Settings.labels_dir`.
- Produces: `class LabelStore(labels_dir: Path, scroll: str, segment: str, volume: str, shape: tuple[int,int])`:
  - Na dysku: `labels_dir/scroll/segment/volume/labels.zarr` z tablicami `ink`, `notink` (zarr v3, uint8, chunk 512×512, blosc zstd) + `meta.json` (`shape`, `created`, `updated`, `tool_version`, `layers_viewed: list[int]`).
  - `apply_stroke(cls: Literal["ink","notink","erase"], points: list[tuple[float,float]], radius: float) -> StrokeResult` (`stroke_id: int`, `bbox: tuple[y0,x0,y1,x1]`). Punkty w pikselach poziomu 0 (x, y); pędzel = kółka o promieniu `radius` wzdłuż odcinków między punktami (krok ≤ radius/2). `ink` ustawia ink=255, notink=0; `notink` odwrotnie; `erase` zeruje oba. Przed zapisem zapamiętuje wycinek bbox obu tablic na stosie cofania (maks. 50).
  - `undo() -> tuple[y0,x0,y1,x1] | None`.
  - `tile(level, ty, tx) -> np.ndarray` RGBA 256×256: ink → `(255,0,60,160)`, notink → `(0,120,255,120)`, reszta przezroczysta; poziom >0 = max-pooling 2^level.
  - `note_layer(layer: int)`; `ink_array()`, `notink_array()` (zarr do eksportu).

- [ ] **Step 1: Failing tests:** `test_stroke_paints_ink_disc` (punkt (100,100) r=5 → `ink[100,100]==255`, `ink[100,110]==0`); `test_notink_overrides_ink`; `test_erase_clears_both`; `test_undo_restores_previous`; `test_undo_stack_limit_50`; `test_persists_after_reopen` (nowy `LabelStore` na tym samym katalogu widzi malunek); `test_stroke_clipped_at_edges` (punkt (-3, 5) r=10 nie rzuca wyjątku); `test_tile_rgba_colors`; `test_bbox_returned`.
- [ ] **Step 2:** pytest → FAIL.
- [ ] **Step 3:** Zaimplementuj (rysowanie na wycinku numpy bbox, zapis tylko bbox).
- [ ] **Step 4:** pytest → PASS.
- [ ] **Step 5: Commit** `"label store with strokes, undo and persistence"`

### Task 7: Eksport etykiet

**Files:**
- Create: `src/scrollkit/export.py`
- Test: `tests/test_export.py`

**Interfaces:**
- Consumes: `LabelStore`.
- Produces:
  - `export_official(store: LabelStore, out_root: Path, volume_res_tag: str, date: str) -> Path` → `out_root/<segment>/ink-labels/<volume_res_tag>/<date>/{inklabels,supervision}.zarr`. `volume_res_tag` w stylu `"2.399um-volume-20251217075048"` (wyliczany z nazwy wolumenu: `<pierwszy token z 'um'>-volume-<ID>` — funkcja `res_tag(volume_name) -> str`). `supervision = 255` gdzie `ink|notink`. Metadane OME 0.5 jak w Global Constraints, `scale` = rozmiar woksela z nazwy × 2^level. Zapis paskami 4096 wierszy (nigdy całe tablice w RAM). Plik `scrollkit.json` obok: metadane z `meta.json`.
  - `export_png(store, out_dir: Path) -> Path` → `inklabels.png`, `mask.png` (=supervision), `notink.png`; `ValueError("Segment too large for PNG export (… px > 400000000); use the official export")` gdy `H*W > 400_000_000`.

- [ ] **Step 1: Failing tests:** `test_res_tag` (`"2.399um-0.22m-78keV-volume-20251217075048"` → `"2.399um-volume-20251217075048"`; `"7.91um-53keV-volume-20241024131838"` → `"7.91um-volume-20241024131838"`); `test_official_layout_and_values` (eksport → otwarcie zarr: `zarr_format==3`, levels `0..5`, `inklabels[0]` == ink, `supervision[0]` == ink|notink jako 255, `attributes["ome"]["version"]=="0.5"`); `test_png_refuses_huge` (`LabelStore` z `shape=(41600,79600)` — tablice puste, bez alokacji → `ValueError`); `test_png_roundtrip_small`; `test_official_export_streams` (monkeypatch: `ink_array()[...]` pełnym slice'em rzuca wyjątek → eksport i tak przechodzi).
- [ ] **Step 2:** pytest → FAIL.
- [ ] **Step 3:** Zaimplementuj.
- [ ] **Step 4:** pytest → PASS.
- [ ] **Step 5: Online test** `test_online_official_labels_compatible`: otwórz oficjalne `PHerc1667/.../ink-labels/2.399um-volume-20251217075048/20260918/inklabels.zarr` przez `open_remote_store`; porównaj `zarr_format`, `dtype`, liczbę poziomów, nazwy osi i zbiór wartości w wycinku 512×512 z miejsca z tuszem (`⊆ {0,255}`) z naszym eksportem. Jeśli oficjalne wartości tuszu to 1 zamiast 255 — zmień stałą w `export.py` i Global Constraints.
- [ ] **Step 6: Commit** `"official ink-labels and PNG export"`

### Task 8: Serwer API i CLI

**Files:**
- Create: `src/scrollkit/server/__init__.py`, `src/scrollkit/server/app.py`, `src/scrollkit/server/state.py`, `src/scrollkit/cli.py`
- Test: `tests/test_server.py` (FastAPI `TestClient`, `Catalog`/store'y podmienione na fixture'y lokalne przez `create_app(settings, catalog=..., store_opener=...)`)

**Interfaces:**
- Consumes: wszystko z Task 2–7.
- Produces: `create_app(settings, catalog=None, store_opener=None) -> FastAPI`; `state.py` trzyma otwarte `SurfaceVolume`/`PredictionOverlay`/`LabelStore` (LRU 8 sztuk). Trasy (ścieżki segmentu w URL: `{scroll}/{segment}/{volume}`):
  - `GET /api/scrolls` → `["PHerc0172", ...]`; `GET /api/scrolls/{scroll}/segments`; `GET /api/segments/{scroll}/{segment}` → `SegmentInfo` + dla każdego wolumenu `levels`, `depth`.
  - `GET /api/tiles/volume/{scroll}/{segment}/{volume}/{level}/{ty}/{tx}.webp?layer&mode=single&radius=0&lo=0&hi=255` (nagłówek `Cache-Control: max-age=86400`).
  - `GET /api/tiles/pred/{scroll}/{segment}/{volume}/{pred}/{level}/{ty}/{tx}.png?threshold=128`
  - `GET /api/tiles/labels/{scroll}/{segment}/{volume}/{level}/{ty}/{tx}.png?v=<int>` (`Cache-Control: no-store`)
  - `POST /api/labels/{scroll}/{segment}/{volume}/stroke` body `{cls, radius, points: [[x,y],...], layer}` → `{stroke_id, bbox}`; `POST .../undo` → `{bbox|null}`; `POST .../export` body `{format: "official"|"png"}` → `{path}` (zapis do `labels_dir/_exports/`).
  - `GET /api/cache` → `{used_bytes, limit_bytes}`.
  - `GET /` → `static/index.html`; `/assets/*` statycznie.
  - `ValueError` → HTTP 422 z komunikatem.
  - CLI: `scrollkit serve [--host 127.0.0.1] [--port 8765] [--cache-dir] [--cache-gb 10] [--labels-dir] [--open-browser/--no-open-browser]`.

- [ ] **Step 1: Failing tests:** `test_tile_endpoint_returns_webp` (status 200, `content-type: image/webp`); `test_invalid_layer_is_422`; `test_stroke_then_label_tile_nonempty`; `test_undo_endpoint`; `test_export_official_endpoint_creates_files`; `test_export_png_too_large_is_422`; `test_cache_endpoint`; `test_index_served`.
- [ ] **Step 2:** pytest → FAIL.
- [ ] **Step 3:** Zaimplementuj (`index.html` zastępczy, dopóki Task 9 nie zbuduje frontendu).
- [ ] **Step 4:** pytest → PASS. Ręcznie: `scrollkit serve` → `curl http://127.0.0.1:8765/api/scrolls` zwraca listę z `PHerc0172`.
- [ ] **Step 5: Commit** `"FastAPI server and CLI"`

### Task 9: Interfejs w przeglądarce

**Files:**
- Create: `web/package.json`, `web/vite.config.ts` (`build.outDir = "../src/scrollkit/static"`, `base: "./"`, proxy `/api` → `127.0.0.1:8765` w dev), `web/index.html`, `web/src/main.ts`, `web/src/api.ts`, `web/src/viewer.ts`, `web/src/brush.ts`, `web/src/panel.ts`, `web/src/style.css`
- Modify: `src/scrollkit/static/` (wynik builda, commitowany)

**Interfaces:**
- Consumes: API z Task 8 (dokładnie te ścieżki i parametry).
- Produces: ekran ze spec §5 „Ekran (szkic)”.

Zachowanie (wszystko musi działać):
- Górny pasek: wybór zwoju → segmentu (wyszukiwanie po tekście) → wolumenu; licznik `Cache: X/Y GB` odświeżany co 10 s.
- OpenSeadragon: trzy warstwy — wolumen (custom tile source; `getTileUrl(level, x, y)` mapuje poziom OSD na poziom wolumenu: najwyższy poziom OSD = poziom 0), predykcja (opcjonalna, wybór z listy; domyślnie ta z `volume_hint` == wybrany wolumen), etykiety (odświeżane przez zmianę `v`).
- Panel: suwak warstwy (0…depth-1, start w środku), tryb `single/max/mean` + promień 1–8, suwaki kontrastu `lo/hi`, nakładka predykcji: włącz/wyłącz, przezroczystość, próg; narzędzia `tusz / nie tusz / gumka`, rozmiar pędzla, przyciski `Cofnij`, `Eksport (oficjalny)`, `Eksport (PNG)` z pokazaniem ścieżki lub komunikatu błędu.
- Rysowanie: gdy aktywne narzędzie, przeciąganie lewym przyciskiem rysuje (podgląd na płótnie nad viewerem), przesuwanie widoku = spacja+przeciąganie lub prawy przycisk; po puszczeniu przycisku `POST stroke` z punktami w pikselach poziomu 0 (konwersja `viewer.viewport.viewerElementToImageCoordinates`) i promieniem w pikselach poziomu 0; po odpowiedzi warstwa etykiet odświeżona.
- Skróty: `[`/`]` warstwa ±1, `1` tusz, `2` nie tusz, `E` gumka, `Ctrl+Z` cofnij, `P` przełącz predykcję.
- Wybór (zwój, segment, wolumen, warstwa, pozycja widoku) w hash URL — odświeżenie strony wraca w to samo miejsce.

- [ ] **Step 1:** `npm create vite` (vanilla-ts) w `web/`, `npm i openseadragon`; zaimplementuj pliki.
- [ ] **Step 2:** `npm run build` → pliki w `src/scrollkit/static/`; `pytest tests/test_server.py::test_index_served` → PASS.
- [ ] **Step 3: Weryfikacja ręczna (built-in browser):** `scrollkit serve`, otwórz demo-segment PHerc0172: obraz się wczytuje, zoom/pan płynne, suwak warstw zmienia obraz, tryb max widocznie różny od single, predykcja nakłada się w zgodzie z obrazem (sprawdź na krawędzi segmentu), pociągnięcie pędzla zostaje po odświeżeniu strony, `Ctrl+Z` cofa, eksport oficjalny zwraca ścieżkę. Zrzut ekranu do `docs/img/screenshot.png`.
- [ ] **Step 4: Commit** `"web viewer with labeling and prediction overlay"`

### Task 10: Colab

**Files:**
- Create: `src/scrollkit/colab.py`, `notebooks/scrollkit_colab.ipynb`
- Test: `tests/test_colab.py`

**Interfaces:**
- Produces: `launch(port: int = 8765, labels_dir: str = "/content/drive/MyDrive/scrollkit-labels", cache_gb: float = 10, mount_drive: bool = True) -> None` — montuje Drive (`google.colab.drive.mount`), startuje uvicorn w wątku demona, czeka aż `/api/cache` odpowie (timeout 30 s), wywołuje `google.colab.output.serve_kernel_port_as_window(port)`. Poza Colabem: `RuntimeError("Not running in Google Colab; use `scrollkit serve`")`.
- Notatnik: komórka 1 `!pip install -q git+https://github.com/<repo>` (repo uzupełnione w Task 11), komórka 2 `from scrollkit.colab import launch; launch()`, komórka markdown z instrukcją.

- [ ] **Step 1: Failing test** `test_launch_outside_colab_raises`.
- [ ] **Step 2:** pytest → FAIL; zaimplementuj; pytest → PASS.
- [ ] **Step 3: Weryfikacja ręczna w Colab Pro (użytkownik):** notatnik się uruchamia, okno z narzędziem otwiera się, malunek zostaje po restarcie środowiska (Drive).
- [ ] **Step 4: Commit** `"Colab launcher and notebook"`

### Task 11: Paczka zgłoszeniowa

**Files:**
- Create: `README.md` (po angielsku: co robi, problem z listy open problems 2026 „full-volume local copies exclude contributors / non-streaming tools”, instalacja `pip install`, Colab badge, skróty, format eksportu, zrzut ekranu, licencja), `docs/submission-2026-12.md` (tekst zgłoszenia do Progress Prize)
- Modify: `notebooks/scrollkit_colab.ipynb` (prawdziwy adres repo)

- [ ] **Step 1:** Pełny zestaw testów: `pytest -v` → PASS; `pytest -m online -v` → PASS.
- [ ] **Step 2:** Test od zera w czystym venv: `pip install .` → `scrollkit serve` działa bez Node.js; cache nie przekracza limitu po 10 min przeglądania (`/api/cache`).
- [ ] **Step 3:** Przykładowe etykiety na demo-segmencie wyeksportowane oficjalnie (do pokazania w zgłoszeniu).
- [ ] **Step 4:** Napisz README i `docs/submission-2026-12.md`.
- [ ] **Step 5: Commit** `"README and December submission materials"`. Publikacja repo na GitHub i wysłanie zgłoszenia — tylko po zgodzie użytkownika.
