# Etap styczniowy: sonda głębokości + rzutowanie etykiet 2D → 3D — projekt (skrócony)

Data: 2026-12-19. Kontynuacja planu miesięcznego (`2026-12-17-scroll-ink-viewer-design.md`, §1 i §6).
Użytkownik: „leć z kolejnymi” — decyzje poniżej podjąłem sam, oznaczone *(moja decyzja)*.

## Po co
- **Sonda głębokości**: na jakiej głębokości leży tusz w danym punkcie? Dziś trzeba przewijać warstwy
  i zgadywać. Sonda pokazuje od razu profil jasności przez 33 warstwy segmentu i dalej w bryłę 3D (±60).
- **Etykiety 3D**: konkurs 3D Ink Detection i przyszłe modele 3D potrzebują etykiet w układzie bryły zwoju,
  a ludzie malują na spłaszczonej powierzchni. Rzutowanie zamienia każde pociągnięcie pędzla w dane 3D.

## Ustalenia z danych (S3, 19.12)
- W magazynie nie ma konwencji etykiet 3D (są tylko `transforms/` między skanami i `representations/predictions`
  z mapami 3D włókien), więc format ustalamy sami *(moja decyzja)*: OME-Zarr w siatce wokseli pełnej
  rozdzielczości skanu zwoju (`volumes/<id>…zarr` poziom 0), żeby nakładał się 1:1 na bryłę.
- Kierunek normalnej i zgodność offset k ↔ warstwa 16+k jest już potwierdzona testem online (etap grudniowy).

## Sonda głębokości
- Narzędzie **Probe (D)**: kliknięcie w obraz → w panelu wykres:
  - jasność w warstwach 0…32 segmentu (średnia z łatki 5×5 px wokół punktu),
  - jeśli segment ma siatkę i bryłę 3D: jasność wzdłuż normalnej od −60 do +60 wokseli (ta sama skala osi,
    offset k narysowany w miejscu warstwy 16+k), osobnym kolorem,
  - pionowa kreska = bieżąca warstwa; kliknięcie w wykres ustawia warstwę (albo offset w widoku głębi).
- API: `GET /api/probe/{s}/{g}/{v}?x=&y=&r=2` → `{x, y, layers:[…33], deep: {offsets:[…], values:[…]} | null,
  deep_reason}`. Piksele 0 (poza segmentem) pomijane w średnich; brak danych → `null` w tablicy.

## Rzutowanie 2D → 3D
- Każdy piksel etykiety (tusz / nie tusz) na powierzchni → odcinek wzdłuż normalnej od `−below` do `+above`
  wokseli *(domyślnie ±2, czyli ~±16 µm — tusz leży na powierzchni; moja decyzja)* → woksele bryły zwoju.
- Wynik: `_exports3d/<scroll>/<segment>/<volume>/<data>/labels3d.zarr` (OME-Zarr 0.5, poziom 0, uint8,
  chunki 128³, zapisywane tylko chunki z etykietami): 0 = nieoznaczone, 1 = nie tusz, 2 = tusz
  (tusz wygrywa przy konflikcie). Atrybuty: skan, segment, siatka, offsety, `origin` = siatka skanu, data,
  wersja narzędzia. Plus `labels3d.json` z bounding boxem i liczbą wokseli każdej klasy.
- Przycisk w sekcji Export: **„3D labels (scroll volume)”**; dostępny tylko gdy jest siatka i bryła 3D
  (ten sam warunek co widok głębi; inaczej wyłączony z powodem).
- Pamięć: przetwarzanie kafelkami 256×256 tylko tam, gdzie są etykiety; zapis kawałkami do Zarr.
  Ogranicznik: > 50 mln wokseli wyniku → błąd z prośbą o mniejszą grubość *(moja decyzja)*.

## Nie-cele
- Brak edycji etykiet bezpośrednio w 3D, brak przeglądarki 3D (od tego jest VC3D / program TK —
  eksport DICOM z grudnia może dostać nakładkę etykiet 3D później).
- Brak transformacji między skanami (`transforms/`) — etykieta trafia do bryły tego samego skanu.

## Testy
- Sonda: profil na sztucznym wolumenie (znana jasność warstw), pomijanie zer, `deep: null` z powodem.
- Rzutowanie: płaska siatka → etykieta na pikselu (u,v) trafia do wokseli (x=u, y=v, z=100±k);
  tusz wygrywa z nie-tuszem; nieważne punkty siatki pomijane; zapis tylko chunków z danymi;
  ogranicznik rozmiaru. Online: rzut małej etykiety na PHerc0172 ląduje w wokselach, których jasność
  zgadza się z warstwą 16 powierzchni.
