# Projekt: przeglądarka segmentów i etykietowanie tuszu (zgłoszenie Progress Prize, grudzień 2026)

Data: 2026-12-17 · Status: do akceptacji

## 1. Po co to jest

Użytkownik chce włączyć się w Vesuvius Challenge (scrollprize.org) i zdobywać **Progress Prizes**
(comiesięczne, najlepsze zgłoszenie $20k, narzędzia się kwalifikują; najbliższy termin **31.12.2026**).

Cel długoterminowy: narzędzie, w którym człowiek ogląda skany zwojów, zaznacza tusz, a model uczy
się na tych zaznaczeniach i szuka tuszu sam. Budujemy je etapami — **każdy miesiąc = jedno samodzielne,
użyteczne zgłoszenie**. Ten dokument opisuje szczegółowo tylko **etap grudniowy**.

### Plan etapów (kolejność uzgodniona, szczegóły późniejszych etapów — osobne projekty)

| Miesiąc  | Zgłoszenie |
|----------|------------|
| Grudzień | Przeglądarka segmentów strumieniowana z S3 + etykietowanie tuszu + eksport etykiet |
| Styczeń  | Rzutowanie etykiet 2D → 3D (do bryły CT) + sonda głębokości |
| Luty     | Uczenie modelu w Colab z aktywnym uczeniem + test generalizacji na innych zwojach |
| Marzec   | „Łowca pierwszych liter” (wskazywanie obszarów 10 liter / 4 cm²) |

Etap grudniowy musi być zaprojektowany tak, żeby kolejne się na nim opierały (patrz §6).

## 2. Cele, nie-cele, anty-cele (etap grudniowy)

**Cele**
- Przeglądanie dowolnego segmentu z publicznego magazynu `s3://vesuvius-challenge-open-data/`
  bez pobierania go w całości: przybliżanie, przesuwanie, suwak warstwy (głębokości), kontrast.
- Tryb „uśrednij N sąsiednich warstw” (max / średnia) — ułatwia dostrzeżenie crackle.
- Ręczne etykietowanie: pędzel i gumka, dwie klasy: **tusz** i **na pewno nie tusz** (reszta = nieoznaczone).
- Zapis etykiet automatyczny, lokalny; eksport w formacie zgodnym z konwencją challenge'u
  (maska PNG w rozdzielczości segmentu, biały = tusz) + osobna maska „nie tusz”.
- Działa w trzech miejscach tym samym kodem: lokalnie (Windows), w Google Colab Pro, na wynajętej VM.
- Lokalna pamięć podręczna ograniczona do **10 GB** (konfigurowalne), z usuwaniem najdawniej używanych kawałków.

**Nie-cele (grudzień)**
- Trenowanie i uruchamianie modeli, rzutowanie do 3D, wykrywanie liter — kolejne etapy.
- Edycja geometrii segmentów / segmentacja — to robi VC3D.
- Konta użytkowników, współdzielenie etykiet przez serwer, praca wielu osób naraz.

**Anty-cele (porażka, nawet jeśli „działa”)**
- Narzędzie wymaga pobrania całego segmentu lub zwoju, zanim cokolwiek pokaże.
- Instalacja dłuższa niż jedno polecenie / jedna komórka w Colab — wtedy społeczność z tego nie skorzysta.
- Etykiety w formacie, którego nie da się użyć w istniejącym kodzie ink-detection z repo `villa`.
- Utrata etykiet (np. po zamknięciu karty przeglądarki lub restarcie Colaba).

## 3. Ograniczenia

- Dane: publiczny bucket S3 (`{SAMPLE_ID}/volumes`, `segments`, `representations`), segmenty w OME-Zarr
  lub jako stosy TIFF, licencja CC-BY-NC 4.0. Odczyt anonimowy.
- Dysk lokalny: ≤ 10 GB na dane.
- Termin pierwszego zgłoszenia: 31.12.2026 (≈ 2 tygodnie).
- Kod open source (warunek nagród); przyszła integracja z VC3D → rdzeń jako zwykła biblioteka Pythona.
- Na Colab serwer jest niedostępny z zewnątrz bez tunelu — trzeba go wystawić (proxy Colaba lub tunel).

## 4. Podejścia (rozważone)

- **A. Aplikacja w przeglądarce + serwer Python** — *wybrane przez użytkownika*. Szybka w budowie, ten sam
  serwer lokalnie / w Colab / na VM, łatwa do udostępnienia innym. Minus: osobne narzędzie obok VC3D
  (łagodzone eksportem w ich formatach i rdzeniem jako biblioteka).
- **B. Wtyczka do VC3D (C++/Qt)** — premiowana przez organizatorów, ale zbyt wolna do zbudowania na 31.12
  i bolesna w kompilacji pod Windows. Odłożona na później.
- **C. Wszystko w notatniku Colab (ipywidgets)** — zero instalacji, ale rysowanie pędzlem i przewijanie
  warstw działa topornie. Odrzucone.

## 5. Jak to działa (decyzje)

Decyzje użytkownika: wariant A; cel Progress Prizes; ≤ 10 GB lokalnie; Colab Pro / VM do obliczeń.
Decyzje oznaczone *(moja decyzja)* — do skorygowania przy czytaniu.

### Architektura
```
[przeglądarka: interfejs]  <—HTTP—>  [serwer Python]  <—fsspec/zarr—>  S3 (open data)
         │                                │
   rysowanie etykiet               pamięć podręczna ≤10 GB (dysk)
                                   magazyn etykiet (dysk / Google Drive w Colab)
```

- **Rdzeń: biblioteka Pythona** (`scrollkit` lub podobna nazwa *(moja decyzja)*): katalog segmentów,
  odczyt fragmentów warstw z OME-Zarr i stosów TIFF, pamięć podręczna, odczyt/zapis etykiet.
  Bez zależności od serwera WWW — żeby kolejne etapy (trening, rzutowanie 3D) i ewentualna integracja
  z VC3D korzystały z niej bezpośrednio.
- **Serwer: FastAPI** *(moja decyzja)* — serwuje kafelki obrazu (PNG/WebP) dla (segment, warstwa lub
  zakres warstw, poziom przybliżenia, x, y), przyjmuje i oddaje etykiety.
- **Interfejs: TypeScript + kafelkowa przeglądarka obrazów** (OpenSeadragon lub Leaflet w układzie płaskim)
  z warstwą płótna do rysowania etykiet *(moja decyzja)*. Zbudowany statycznie i dołączony do pakietu
  Pythona, więc użytkownik nie potrzebuje Node.js.
- **Uruchomienie:** `pip install …` i `scrollkit serve` lokalnie; w Colab jedna komórka, która instaluje,
  startuje serwer i otwiera go przez proxy Colaba (`google.colab.output.serve_kernel_port_as_window`)
  *(moja decyzja; tunel zewnętrzny tylko jako zapas)*.

### Ekran (szkic)
```
┌───────────────────────────────────────────────────────────────┐
│ Zwój: [PHerc… ▼]  Segment: [szukaj… ▼]   Cache: 3.1/10 GB     │
├──────────┬────────────────────────────────────────────────────┤
│ Warstwa  │                                                    │
│ [==|===] │                                                    │
│ 32 / 65  │             obraz segmentu (zoom/pan)              │
│ Uśredn.  │          + półprzezroczyste etykiety               │
│ ○ brak   │                                                    │
│ ● max 5  │                                                    │
│ Kontrast │                                                    │
│ [=|====] │                                                    │
│ Narzędzia│                                                    │
│ ✎ tusz   │                                                    │
│ ✎ nie    │                                                    │
│ ⌫ gumka  │                                                    │
│ [Eksport]│                                                    │
└──────────┴────────────────────────────────────────────────────┘
```
Skróty klawiszowe: kółko = zoom, spacja+przeciąganie = przesuwanie, `[` `]` = warstwa, `1/2/E` = narzędzia,
`Ctrl+Z` = cofnij.

### Etykiety
- Przechowywane jako maski w rozdzielczości segmentu, zapisywane kafelkami (żeby duży segment nie
  wymagał trzymania całej maski w pamięci) *(moja decyzja)*; zapis automatyczny po każdym pociągnięciu.
- W Colab domyślny katalog etykiet na zamontowanym Google Drive — żeby restart nie kasował pracy.
- Eksport: `<segment>_inklabels.png` (biały = tusz) i `<segment>_notink.png` (biały = na pewno nie tusz)
  + plik JSON z metadanymi (segment, warstwy, na których etykietowano, wersja narzędzia).
- Format etykiet ma być wejściem dla etapu styczniowego (rzutowanie 3D) bez konwersji.

### Pamięć podręczna
- Kawałki (chunki) pobrane z S3 trzymane na dysku, limit domyślnie 10 GB, usuwanie LRU.
- Licznik zajętości widoczny w interfejsie.

### Ustalenia po recenzji *(moje decyzje)*
- **Źródła danych w grudniu: tylko segmenty z gotowym wolumenem powierzchni w Zarr**
  (np. `PHerc0172/segments/<id>/surface-volumes/*.zarr`). Starsze segmenty jako stosy TIFF
  nie dają się czytać kawałkami i złamałyby limit 10 GB — wsparcie później. Segmenty mające tylko siatkę
  (renderowanie z bryły 3D w locie) — poza grudniem.
- **Format eksportu (poprawione 18.12 po sprawdzeniu bucketu):** organizatorzy publikują dziś etykiety jako
  `<segment>/ink-labels/<rozdzielczość>-volume-<id>/<YYYYMMDD>/inklabels.zarr` + `supervision.zarr`
  (OME-Zarr 0.5, zarr v3, uint8, shardy, poziomy 0–5; `supervision` = obszar oznaczony). To jest
  **główny format eksportu**. Układ z Grand Prize 2023 (`inklabels.png` + `mask.png`, plus `notink.png`)
  — eksport dodatkowy, tylko dla segmentów do 400 mln pikseli.
- **Do czego przypięta jest etykieta (poprawione 18.12):** do pary (segment, wolumen powierzchni), w siatce
  pikseli tego wolumenu — tak jak w oficjalnym układzie, bo wolumeny tego samego segmentu mają różne
  rozdzielczości (np. 7.91 µm vs 2.4 µm vs 1.129 µm). Przenoszenie etykiet między wolumenami — później.
- Wolumeny powierzchni bywają zarr v2 (bez kompresji) albo zarr v3 z shardami — oba muszą działać.
- Segment może mieć kilka wolumenów powierzchni (z różnych skanów) — w interfejsie wybór wolumenu.

### Decyzje użytkownika po recenzji
- **Nakładka z gotowymi przewidywaniami tuszu już w grudniu.** Bucket zawiera predykcje modeli
  organizatorów (pliki TIFF przy segmentach). Interfejs pokazuje je jako półprzezroczystą warstwę
  (wybór predykcji, suwak przezroczystości, próg), żeby etykietowanie polegało na poprawianiu modelu.
  To samo API nakładek posłuży w lutym własnemu modelowi.
- **Demo na nieodczytanym zwoju** (kandydat: PHerc0172), **testy na zwoju odczytanym** z istniejącymi
  etykietami tuszu — do sprawdzenia, czy odczyt, wyrównanie nakładek i eksport są poprawne.

## 6. Co musi przetrwać do kolejnych etapów
- Odczyt współrzędnych 3D segmentu (tifxyz / siatka OBJ) — w grudniu wystarczy, że biblioteka umie go
  wczytać; użyty zostanie w styczniu do rzutowania etykiet do 3D.
- API serwera z miejscem na warstwy nakładane z modelu (mapa prawdopodobieństwa tuszu) — w lutym.

## 7. Zgłoszenie na 31.12
- Publiczne repo (licencja open source — do wyboru przez użytkownika, domyślnie MIT *(moja decyzja)*),
  README z GIF-em/krótkim nagraniem, notatnik „Otwórz w Colab”.
- Przykładowe etykiety na jednym segmencie jako demonstracja.
- Opis zgłoszenia: problem „narzędzia wymagają pełnych kopii lokalnych” z listy otwartych problemów
  2026 i jak narzędzie go rozwiązuje.

## 8. Zostawione budowniczemu
- Dokładny układ katalogów kodu, nazwy modułów i punktów API.
- Wybór między OpenSeadragon a Leaflet, format kafelków, rozmiar kafelka.
- Sposób normalizacji jasności (percentyle itp.) i domyślne wartości kontrastu.
- Strategia testów (z zastrzeżeniem: logika rdzenia — odczyt, cache, etykiety — testowana automatycznie).
