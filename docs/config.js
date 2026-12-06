// ---- The things you can edit on this site ------------------------------------------------------------------
// COLAB_URL:   opens the app in Google Colab (works as it is; no hosting needed)
// DEMO_URL:    address of a hosted copy of the app, if you ever get one (leave "" otherwise); it is then embedded on the page
// VIDEO_URL:   link to the project video (YouTube / Vimeo / Google Drive public link). Leave "" to hide it.
// SCREENSHOTS: pictures of the app. Put the image files in docs/img/ and list them, for example:
//              [ {src: "img/screenshot-overhead.png", caption: "Overhead photo: foods, grams and calories"},
//                {src: "img/screenshot-angled.png",   caption: "Angled photo: whole-plate estimate"} ]
window.SITE = {
  COLAB_URL: "https://colab.research.google.com/github/Cody935/SEA700-Project/blob/main/app/run_in_colab.ipynb",
  DEMO_URL: "",
  VIDEO_URL: "",
  SCREENSHOTS: [
    {src: "img/screenshot-overhead.png", caption: "The app on one of our own photos (rice with braised pork, taken from above, default 26 cm plate setting). The total looks high for one bowl: the estimate depends strongly on the plate-diameter setting."},
    {src: "img/own-photo.png", caption: "Same photo, left to right: ingredient outlines, predicted food height, and the label from the dish detector (wrong: it is not tofu)."}
  ]
};
