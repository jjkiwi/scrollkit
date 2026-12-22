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

## Etap D, po dostrajaniu: koder 3D wstępnie uczony (DINO)

Pytanie: czy sieć o innej budowie widzi tusz, który gubią wszystkie trzy obecne modele?

**Skąd pomysł.** `reader-v3`, `reader-v4` i `argus-v3` to ta sama sieć (34,5 mln parametrów), a głębokością zajmuje się w niej tylko
wejście 3D: 7 425 parametrów. Pomiar na 4 segmentach z oficjalnymi etykietami (PHerc0841 x3, PHerc0009B):
- przy 10% fałszywego tuszu 9-35% prawdziwego tuszu gubią wszystkie trzy modele naraz;
- ResNet3D organizatorów na skanie 2,4 µm ma średnią trafność (AP) 0,831, a średnia trzech 0,791. Budowa sieci i dokładność skanu są tu
  pomieszane, a etykiety mogły powstać z pomocą podobnego modelu, więc to wskazówka, nie dowód;
- mała sieć, która dostała średnią trzech map i surowe warstwy, nie poprawiła wyniku na żadnym z 3 fragmentów PHerc0841. Test był mały,
  ale nie wspiera prostego powiększania wejścia 3D.

**Porównanie.** Te same dane, etykiety, podział i ten sam czas GPU:
1. obecna sieć (punkt odniesienia);
2. sieć z koderem DINO organizatorów: `dinovol_8um_ps192_102126` (643 MB) albo `dinovol_ps8_9.6um_101626` (480 MB). Najpierw koder
   zamrożony i uczony tylko dekoder.

Każdy wariant liczymy z dwoma ziarnami losowymi, żeby odróżnić zysk od przypadku. Pliki pobierają się w Colabie, nie na laptop.

**Próg przyjęcia (ustalony przed uczeniem).** Sieć DINO zostaje, jeśli dodana do średniej modeli:
- podnosi średnią AP na 4 segmentach co najmniej o 0,01 przy obu ziarnach;
- nie pogarsza żadnego segmentu o więcej niż 0,01;
- przechodzi te same testy na zmyślanie co etap C (odwrócone warstwy, czysty papirus).

Sama nie musi być lepsza od obecnej sieci: wystarczy, że myli się w innych miejscach.

**Zanim zaczniemy:**
- licencja: oba pliki DINO nie mają opisu ani licencji. Pytanie o wersję 9,6 µm jest już zadane (ScrollPrize/villa, zgłoszenie 2946,
  bez odpowiedzi 2026-12-22);
- **DINO 9,6 µm nie jest w pełni „bez etykiet”.** Według tego zgłoszenia jego konfiguracja zawiera też cel związany z tuszem, a wśród
  39 skanów są PHerc0139, PHerc1667 i PHercParis4. PHerc1667 nie może więc służyć jako zwój testowy. Wersję 8 µm trzeba sprawdzić;
- sprawdzić, czy plik wczytuje się kodem z villa (`pretrained_backbones`), i zmierzyć czas jednego kroku na GPU przed pełnym uczeniem.

## Czego nie robimy teraz

- Uczenia od zera i większej sieci.
- Naśladowania trójki jednym modelem (wariant B).
- PHerc0800. Jeśli tam wejdziemy, wyników nie publikujemy przed ogłoszeniem nagrody, a obszar zgłoszenia nie może być w danych uczących.

## Decyzje podjęte przeze mnie

`argus-v3` jako start, w081 do nauki i w087 do sprawdzenia, ZIP zamiast obowiązkowego Drive, zamrożony koder, progi w tabeli.
Dotychczasowe uczenie na `timesformer` zostaje w starym notatniku bez zmian.
