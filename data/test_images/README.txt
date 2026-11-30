Anh test T02 (tao boi colab/make_test_images.py). Dem vat the: YOLO11n .pt tren anh GT, conf>=0.5, imgsz 640.

[rain] nguon: https://huggingface.co/datasets/dronefreak/Rain13K (test/Rain100L) ; 100 ung vien, 68 co vat the
  2.png 480x320: 6 vat the ['cow']
  79.png 480x320: 5 vat the ['giraffe']
  88.png 480x320: 4 vat the ['frisbee', 'person']
  100.png 320x480: 4 vat the ['person', 'umbrella']

[noise] nguon: https://github.com/clausmichele/CBSD68-dataset (original_png) + N(0,25/255), np.random.seed(0), per image in saved order ; 68 ung vien, 42 co vat the
  cbsd68_0053.png 481x321: 5 vat the ['giraffe']
  cbsd68_0052.png 481x321: 3 vat the ['zebra']
  cbsd68_0040.png 481x321: 3 vat the ['horse']
  cbsd68_0045.png 481x321: 3 vat the ['cow', 'horse', 'person']

[lowlight] nguon: https://huggingface.co/datasets/geekyrakshit/LoL-Dataset/resolve/main/lol_dataset.zip (eval15) ; 15 ung vien, 7 co vat the
  lol_79.png 600x400: 1 vat the ['microwave']
  lol_493.png 600x400: 1 vat the ['bottle']
  lol_748.png 600x400: 1 vat the ['potted plant']
  lol_146.png 600x400: 1 vat the ['umbrella']

[haze] nguon: https://huggingface.co/datasets/desonglll/reside-SOTS/resolve/main/SOTS.zip (outdoor) ; 80 ung vien, 49 co vat the
  sots_0042_0.8_0.2.png 480x640 (resize bicubic tu 550x733): 6 vat the ['bench', 'person']
  sots_0076_0.8_0.2.png 550x351: 6 vat the ['bicycle', 'person']
  sots_0090_0.85_0.12.png 550x562: 6 vat the ['bicycle', 'car', 'person']
  sots_0146_0.8_0.2.png 550x413: 6 vat the ['car', 'person']

[blur] nguon: https://huggingface.co/datasets/snah/GOPRO_Large/resolve/main/GOPRO_Large.zip (test) ; 38 ung vien, 31 co vat the
  GOPR0854_11_00_000097.png 640x360 (cat vung (320, 0, 960, 360) tu 1280x720): 6 vat the ['bus', 'car']
  GOPR0410_11_00_000151.png 640x360 (cat vung (640, 360, 1280, 720) tu 1280x720): 5 vat the ['car', 'person', 'potted plant', 'truck']
  GOPR0881_11_01_000240.png 640x360 (cat vung (0, 360, 640, 720) tu 1280x720): 4 vat the ['person', 'potted plant']
  GOPR0385_11_01_003021.png 640x360 (cat vung (0, 180, 640, 540) tu 1280x720): 4 vat the ['person']
