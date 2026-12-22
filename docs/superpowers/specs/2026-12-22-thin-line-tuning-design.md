# Dostrajanie modelu tuszu do PHerc0172 na cienkich liniach (etap C)

Status: projekt do akceptacji. Etap A (średnia trzech modeli w Colabie) jest zbudowany; jego wynik na w081 jest wejściem tego etapu.

## Po co

Trzy najlepsze publiczne modele widziały z PHerc0172 tylko 4 segmenty (w062, w078, w079, w080), a wzorcem były rozmyte mapy
z tego samego skanu. Użytkownik umie wskazać kreski, których jest pewien, a scrollkit ma pędzel. Chcemy modelu, który na tym
zwoju rysuje czytelniejsze litery, i rzetelnego porównania, które nadaje się na zgłoszenie do Progress Prize.

## Kiedy w ogóle to robić

Najpierw oglądamy mapę `mine-combined` na w081.
- Litery są czytelne: C ma sens tylko tam, gdzie mapa się rwie. Zaczynamy od odczytu, nie od uczenia.
- Litery są widoczne, ale zlane lub poszarpane: robimy C.
- Mapa gorsza niż stara mapa organizatorów: najpierw szukamy przyczyny (skala 7,91 µm, inna energia), nie uczymy.

## Rozważone sposoby

| Sposób | Za | Przeciw |
|---|---|---|
| **1. Cienkie linie + strata ScribblePU, uczony tylko dekoder (wybrany)** | nieoznaczone kreski nie są uczone jako tło; minuty na GPU; koder zostaje, więc mniej zapominania | zależne od staranności linii |
| 2. Pełne maski tusz / nie tusz | prosta strata | trzeba zamalować całe litery, pominięta kreska psuje uczenie |
| 3. Etykiety ze średniej trzech modeli | bez malowania | model uczy się własnych błędów, nic nowego nie wnosi |

## Co robi użytkownik

1. Otwiera w081 z mapą `mine-combined`, przybliża literę i wyłącza nakładkę klawiszem P przed oceną.
2. Prowadzi pędzlem „tusz” cienką linię środkiem kreski. Tylko tam, gdzie jest pewien litery. Nie domyka liter z domysłu.
3. Pędzlem „nie tusz” maluje 5-10 pasów gładkiego papirusu między wierszami.
4. To samo, mniej, robi na w087. **w087 nigdy nie trafia do uczenia**, służy tylko do sprawdzenia.
5. Wysyła etykiety do Colaba i uruchamia notatnik.

Cel na pierwszą próbę: ok. 60 liter na w081 i ok. 30 na w087. To moja propozycja, nie zmierzony próg.

## Co powstaje

- **Pędzel „linia”:** stała szerokość 3 px skanu niezależnie od przybliżenia (dziś szerokość zależy od zoomu).
- **Paczka etykiet:** przycisk w sekcji Export zapisuje ZIP z etykietami wybranych segmentów. Colab przyjmuje go przez wgranie
  pliku, więc Google Drive nie jest potrzebny. Synchronizacja przez Drive zostaje bez zmian.
- **Notatnik „Dostrajanie”:** wczytuje paczkę, uczy, sprawdza i oddaje mapy w tym samym układzie co etap A.

## Uczenie

- Start: `argus-v3` (najlepszy pojedynczy model w naszym pomiarze). Każda runda zaczyna od niego, nie od poprzedniej rundy.
- Uczony jest dekoder, koder jest zamrożony.
- Strata: `BrierNNPULoss` z pakietu ScribblePU (MIT, wersja de1c223). Linie to pewny tusz, reszta kafelka jest nieoznaczona, a
  pasy „nie tusz” są pewnym tłem.
- `alpha` = szerokość kreski / (3 px × udział narysowanych kresek); przy braku pewności raczej za duża niż za mała.
- Połowa każdej paczki to powtórka ze zbioru `reader-v2-labels` (MIT) z innych zwojów, żeby model nie zapomniał reszty.
- Koniec po stałej liczbie kroków. Liczby kroków nie dobieramy na segmentach testowych.

## Sprawdzian (progi ustalone przed uczeniem)

| Pytanie | Dane | Próg przyjęcia |
|---|---|---|
| Czy lepiej widzi tusz na PHerc0172? | linie i pasy z w087 | lepsze rozdzielenie linii od pasów niż `argus-v3` i niż średnia trzech |
| Czy nie zapomniał reszty? | PHerc0841, 3 segmenty, oficjalne etykiety | trafność (AP) spada najwyżej o 0,01 |
| Czy nie zmyśla? | w087 czytany w odwrotnej kolejności warstw | litery znikają |
| Czy nie dorysowuje tuszu? | pasy „nie tusz” z w087 | fałszywego tuszu nie więcej niż w średniej trzech |

Runda, która nie spełnia któregokolwiek progu, dostaje w raporcie „nieprzyjęta”, ale mapę można obejrzeć.

Ograniczenia, które trafiają do raportu: PHerc0172 nie ma oficjalnych etykiet, a linie na w087 rysuje ta sama osoba, która widziała mapy
modeli. Wynik mówi więc „zgodniej z okiem użytkownika”, a nie „udowodniono litery”. w081 leży obok w080, który modele znały.

## Czego nie robimy teraz

- Uczenia od zera i większej sieci.
- Naśladowania trójki jednym modelem (wariant B).
- PHerc0800. Jeśli tam wejdziemy, wyników nie publikujemy przed ogłoszeniem nagrody, a obszar zgłoszenia nie może być w danych uczących.

## Decyzje podjęte przeze mnie

`argus-v3` jako start, w081 do nauki i w087 do sprawdzenia, ZIP zamiast obowiązkowego Drive, zamrożony koder, progi w tabeli.
Dotychczasowe uczenie na `timesformer` zostaje w starym notatniku bez zmian.
