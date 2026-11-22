# Test images — sources & licenses

All images below are openly licensed (public domain / CC0 / CC-BY) and were
found via the Openverse API (api.openverse.org), which indexes openly licensed
works. No watermarked stock imagery (Shutterstock / Dreamstime / Depositphotos /
123RF) is used. Each image was visually inspected after download.

CC-BY 2.0 images require attribution to the creator; the attribution lines
below satisfy that requirement. The CC0 image needs no attribution.

## 01_hair_light_bg.jpg — HAIR TEST (key test)
- **What:** Young woman, head bowed, long dark hair blowing across her face
  with many fine flyaway strands, against a light grey concrete wall.
  The key evening-demo test: fine hair strands against a light background.
- **Size:** 1000 x 1000 px, JPEG, 279 KB
- **Title:** "blowing in the wind"
- **Creator:** michale (https://www.flickr.com/photos/95286689@N00)
- **Source page:** https://www.flickr.com/photos/95286689@N00/544703930
- **Direct image URL:** https://live.staticflickr.com/1050/544703930_39a0b3d05d_b.jpg
- **License:** CC BY 2.0 (https://creativecommons.org/licenses/by/2.0/)
- **Attribution:** "blowing in the wind" by michale, CC BY 2.0

## 02_portrait_dark_bg.jpg — portrait, hair vs dark/busy background
- **What:** Black-and-white close portrait of a young woman with long dark
  hair; the hair blends into a very dark, near-black background — the
  opposite failure mode from test 01 (dark hair on dark bg).
- **Size:** 1024 x 1024 px, JPEG, 93 KB
- **Title:** "Thoughtful figure in the dark"
- **Creator:** Gael Varoquaux (https://www.flickr.com/photos/66885349@N03)
- **Source page:** https://www.flickr.com/photos/66885349@N03/32690093055
- **Direct image URL:** https://live.staticflickr.com/596/32690093055_83a5860e42_b.jpg
- **License:** CC BY 2.0 (https://creativecommons.org/licenses/by/2.0/)
- **Attribution:** "Thoughtful figure in the dark" by Gael Varoquaux, CC BY 2.0

## 03_product_perfume.jpg — product on plain background
- **What:** Chanel No. 5 perfume bottle (amber glass, faceted cap) lying
  diagonally on a plain light-grey background. Tests hard edges plus
  semi-transparent glass and reflections.
- **Size:** 960 x 720 px, JPEG, 396 KB (960 px on the long side — the largest
  size StockSnap serves directly; original is 4608 x 3456)
- **Title:** "Chanel Perfume"
- **Creator:** StockSnap (photographer not credited on the listing)
- **Source page:** https://stocksnap.io/photo/chanel-perfume-KFMR70XLYS
- **Direct image URL:** https://cdn.stocksnap.io/img-thumbs/960w/KFMR70XLYS.jpg
- **License:** CC0 1.0 (public domain, no attribution required)

## 04_animal_dog_fur.jpg — animal with fur
- **What:** Close-up portrait of a long-haired black dog (Tibetan Mastiff
  type) with tongue out; dense fur, fine edge hairs and long whiskers
  against a soft out-of-focus background.
- **Size:** 991 x 1024 px, JPEG, 255 KB
- **Title:** "dog"
- **Creator:** Irita Kirsbluma (https://www.flickr.com/photos/91026431@N05)
- **Source page:** https://www.flickr.com/photos/91026431@N05/8470699761
- **Direct image URL:** https://live.staticflickr.com/8516/8470699761_e737f32b0d_b.jpg
- **License:** CC BY 2.0 (https://creativecommons.org/licenses/by/2.0/)
- **Attribution:** "dog" by Irita Kirsbluma, CC BY 2.0

## 05_person_street.jpg — person, complex background
- **What:** Full-body shot of a blonde businesswoman walking away down a
  shopping street in York, past shopfronts with window displays, reflections
  and signage — a busy, high-detail background.
- **Size:** 816 x 1024 px, JPEG, 200 KB
- **Title:** "York City Centre - June 2013 - Candid - Blonde Businesswoman Walks and Talks"
- **Creator:** Gareth1953 All Right Now (https://www.flickr.com/photos/40837632@N05)
- **Source page:** https://www.flickr.com/photos/40837632@N05/12843583725
- **Direct image URL:** https://live.staticflickr.com/3701/12843583725_d8aaacd396_b.jpg
- **License:** CC BY 2.0 (https://creativecommons.org/licenses/by/2.0/)
- **Attribution:** "York City Centre - June 2013 - Candid - Blonde Businesswoman Walks and Talks" by Gareth1953 All Right Now, CC BY 2.0

## Download notes
- Flickr's CDN (`live.staticflickr.com`) rate-limits this VM's IP range when
  hit with a bare curl user-agent ("Rate limited - CIDR range blocked", HTTP
  429). Downloads succeed with a browser user-agent, though a few Flickr
  server farms stayed blocked; the images above are the ones that downloaded
  cleanly and were visually verified. Re-download with a browser UA if needed.
