# Credits

DINO.mp4 is an independent experiment. It uses [Meta DINOv3](https://github.com/facebookresearch/dinov3) with [ViT-B/16 weights distributed via timm](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m) for offline training supervision. The deployed convolutional student is distilled from that teacher. The [DINOv3 license](DINO-LICENSE.md) accompanies the student. The decoder performs the runtime computation described by the [H.264 standard](https://www.itu.int/rec/T-REC-H.264/en).

Max Bridgland’s Neuron.ttf inspired the project. [This Video Thinks](https://github.com/divagr18/this-video-thinks) demonstrated H.264 digit recognition.

## Media

* [Wolf b-roll](https://commons.wikimedia.org/wiki/File:Wolf_b-roll_footage.webm) by Yellowstone National Park, National Park Service, public domain. The pale wolf shot begins at 198 seconds. The example uses cropped RGB inputs and a single hand-drawn outline.
* [Hummingbird feeding closeup 2000fps](https://commons.wikimedia.org/wiki/File:Hummingbird_feeding_closeup_2000fps.webm) by HopefullyUsefulContribution, released into the public domain. The source is high-speed footage. The launch film uses the 30 fps playback from 99.7 and 153.2 seconds, cropped before inference.
* [Heceta Head Lighthouse](https://www.loc.gov/item/2011630323/) and [Milo the border collie](https://www.loc.gov/item/2017688989/) by Carol M. Highsmith, Library of Congress, no known restrictions on publication. The launch film also uses [Town Clock in Dubuque](https://www.loc.gov/item/2016630499/) by Highsmith.
* [Yellow tabby](https://commons.wikimedia.org/wiki/File:Yellow_Tabby_Cat_Lying_on_the_Floor.jpg) by Asabae2752 and [Tuxedo](https://commons.wikimedia.org/wiki/File:Tuxedo-3404592_960_720.jpg) by dcallen10, CC0.
* The original instrumental score in the launch edit was created for this film with Sound. The source footage audio is excluded.

Images were resized and cropped for the model. The illustrated cutouts use the original colors and the decoder’s binary masks. False color is a display transform of decoded feature channels. No predicted silhouettes were redrawn.


## Additional photographs

The overview and final montage draw from the Carol M. Highsmith Archive, Prints and Photographs Division, Library of Congress. Its item records report no known restrictions on publication. The winter lighthouse is [White Shoal Light in winter](https://commons.wikimedia.org/wiki/File:White_Shoal_Light_winter.jpg) by Jeff Hall, U.S. Coast Guard, public domain. The [first 91 photographs](Results/photo-index.json) and [additional 148 photographs](Results/collection5.json) include item links, titles and credit information. The [film index](Results/film-inputs.json) uses zero-based indices into the two lists concatenated in that order. The 114 noncentral wall positions use those indices in reading order. Six feature images from the opening grid form the center. See the [Highsmith Archive](https://loc.gov/pictures/collection/highsm/) for the collection record.

The six stills used for scene labels and depth are the aspen road, the stone church, the Gunnison meadow, the town clock, the two wranglers and the coastal rocks.

* [Aspen trees along the high dirt road leading to Crested Butte, Colorado, from the distant Crystal River Valley](https://www.loc.gov/item/2015633794/)
* [The Pisgah Presbyterian Church, a country church completed in 1812 as a replacement for an original 1784 log-cabin church in rural Woodford County, near the town of Versailles](https://www.loc.gov/item/2020722132/)
* [Red Barn near East Haddam, Connecticut](https://www.loc.gov/item/2012630441/)
* [The Town Clock on Main Street in downtown Dubuque, Iowa](https://www.loc.gov/item/2016630499/)
* [Antique trucks and cars along the road, Montana](https://www.loc.gov/item/2010630870/)
* [Tidal rock columns known as "sea stacks," off Cannon Beach on the Oregon Coast of the Pacific Ocean. The largest is called Haystack Rock](https://www.loc.gov/item/2018698868/)
* [Heceta Head Lighthouse, Yachats, Oregon](https://www.loc.gov/item/2011630323/)
* [Grand Teton National Park, Jackson Hole, Wyoming](https://www.loc.gov/item/2011636226/)
* [A block along the National Road in Wheeling, West Virginia, that includes the El Villa Apartment Building](https://www.loc.gov/item/2015632027/)


* [Washington Gulch Road, Gunnison County, Colorado](https://www.loc.gov/item/2015633491/)
* [Wranglers riding from the corral to the pasture](https://www.loc.gov/item/2017688995/)
* [Country road in rural America](https://www.loc.gov/item/2011634023/)
