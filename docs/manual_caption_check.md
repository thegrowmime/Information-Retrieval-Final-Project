# Pengecekan Manual 28 Caption BLIP (Sampel Acak, `seed=42`)

Dilakukan pemeriksaan visual langsung terhadap 28 pasangan gambar CUB-200-2011 dan *caption* otomatis yang dihasilkan oleh `Salesforce/blip-image-captioning-base`.

| No | ID Gambar | Spesies Asli (Ground Truth) | Caption BLIP | Penilaian Kualitas | Catatan Observasi Visual |
|---|---|---|---|---|---|
| 1 | `cub_1310` | Crested Auklet | `a bird with a fish in its mouth` | Kurang Tepat | Paruh oranye melengkung salah dikenali BLIP sebagai ikan; jambul terlewat |
| 2 | `cub_0229` | Shiny Cowbird | `a black bird sitting on the ground` | Akurat | Warna hitam dan posisi di tanah sesuai |
| 3 | `cub_0052` | Red-cockaded Woodpecker | `a woodpeart climbing on a tree` | Parsial (Typo) | Aksi memanjat pohon tepat, namun terjadi salah ketik token `"woodpeart"` |
| 4 | `cub_1519` | Bobolink | `a bird sitting in the tall grass` | Akurat (Generik) | Latar rumput tinggi benar, ciri warna hitam-kuning tidak disebut |
| 5 | `cub_0564` | Acadian Flycatcher | `a small bird perched on a branch` | Akurat (Generik) | Posisi dan ukuran benar, tanpa detail warna/garis sayap |
| 6 | `cub_0502` | Scarlet Tanager | `a red bird perched on a branch with green leaves` | Sangat Akurat | Warna merah, ranting, dan daun hijau tercatat lengkap |
| 7 | `cub_0458` | Cape May Warbler | `a small bird perched on a tree branch` | Akurat (Generik) | Melewatkan warna kuning bergaris gelap di dada |
| 8 | `cub_0286` | Cactus Wren | `a bird sitting on a branch` | Akurat (Generik) | Melewatkan corak bintik dan latar langit biru |
| 9 | `cub_1509` | Brewer Blackbird | `a black bird standing on the sand` | Sangat Akurat | Warna dan latar pasir sesuai |
| 10 | `cub_0210` | Cactus Wren | `a bird perched on a tree branch` | Akurat (Generik) | Posisi benar, detail spesies/pola bulu hilang |
| 11 | `cub_1386` | Kentucky Warbler | `a yellow bird perched on a tree branch` | Sangat Akurat | Warna kuning dan latar batang/ranting pohon tepat |
| 12 | `cub_1517` | Brewer Sparrow | `a bird sitting on top of a bush` | Sangat Akurat | Posisi di puncak semak sesuai |
| 13 | `cub_1828` | Henslow Sparrow | `a small bird perched on a branch` | Akurat (Generik) | Ukuran dan posisi benar, tanpa nama/warna |
| 14 | `cub_1117` | White-necked Raven | `two birds flying in the sky` | Salah (Halusinasi) | Sebenarnya 1 burung dengan pantulan bayangan di air dianggap 2 burung |
| 15 | `cub_0179` | House Wren | `a bird perched on a branch in the woods` | Sangat Akurat | Posisi di ranting berlatar hutan tepat |
| 16 | `cub_1210` | Green Violetear | `a bird sitting on a branch` | Kurang Lengkap | Melewatkan warna hijau metalik mencolok dan jenis kolibri |
| 17 | `cub_0865` | Canada Warbler | `a bird is perched on a tree branch` | Akurat (Generik) | Posisi tepat, warna kuning tidak disebut |
| 18 | `cub_0066` | Loggerhead Shrike | `a bird perched on a branch with leaves` | Kurang Tepat | Burung bertengger di kawat berduri, bukan ranting berdaun |
| 19 | `cub_0062` | Red-winged Blackbird | `a black bird sitting on top of a plant` | Akurat (Generik) | Warna hitam dan posisi benar, bercak merah sayap terlewat |
| 20 | `cub_0192` | Common Tern | `a white bird flying over a body of water` | Sangat Akurat | Warna putih, aksi terbang, dan air tercatat tepat |
| 21 | `cub_0448` | White Pelican | `a white pekin spreads its wings` | Salah Istilah | Pelikan putih disebut `"pekin"` (bebek Peking) oleh BLIP |
| 22 | `cub_0477` | Nelson Sharp-tailed Sparrow | `a small bird sitting on top of a dry grass` | Sangat Akurat | Ukuran kecil dan rumput kering sesuai |
| 23 | `cub_1035` | Laysan Albatross | `a bird flying in the sky with a blue sky background` | Sangat Akurat | Aksi terbang dan latar langit biru tepat |
| 24 | `cub_1233` | Nashville Warbler | `a small bird perched on a branch in a tree` | Akurat (Generik) | Posisi tepat, warna kuning zaitun dan kepala abu terlewat |
| 25 | `cub_0055` | Baltimore Oriole | `a bird sitting on a branch with a green background` | Akurat (Generik) | Latar hijau tepat, namun warna oranye terang burung terlewat |
| 26 | `cub_1150` | Cliff Swallow | `a bird sitting on top of a barbed fence` | Sangat Akurat | Kawat berduri terdeteksi sangat akurat |
| 27 | `cub_0408` | Rose-breasted Grosbeak | `a bird perched on a branch with leaves` | Akurat (Generik) | Ranting dan daun benar, pola hitam-putih-merah terlewat |
| 28 | `cub_1467` | American Three-toed Woodpecker | `a bird is perched on a tree` | Akurat (Generik) | Posisi di pohon benar, jenis pelatuk dan pola hitam-putih terlewat |

### Kesimpulan Pengecekan Manual
* **Sangat Akurat & Spesifik**: 10/28 (`35.7%`)
* **Benar tapi Terlalu Generik (warna/spesies/atribut terlewat)**: 13/28 (`46.4%`)
* **Kesalahan Objek / Typo / Halusinasi**: 5/28 (`17.9%` — termasuk `"woodpeart"`, `"pekin"`, halusinasi pantulan air, dan salah identifikasi paruh/kawat)
* **Dampak pada BM25**: Karena BM25 hanya mengindeks teks caption BLIP, banyak kata kunci spesies (`woodpecker`, `pelican`, `hummingbird`) dan atribut visual (`green`, `orange`, `striped`) tidak muncul pada dokumen relevan sehingga memicu *lexical gap* yang nyata.
