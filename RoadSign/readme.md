## Traffic Sign Recognition

Traffic sign recognition is implemented using neural networks.

#### Stages:
1) [Training data preparation](start_createDataSetOnPatters.py): 
  
    * [x] Downloading all sign classes and their names
     
        * [x] [<b>GTSRB</b>](http://benchmark.ini.rub.de/?section=gtsrb&subsection=dataset) dataset
        * [x] [<b>DorZnaki</b>](http://www.artpatch.ru/dorznaki.html) dataset 
        * [x] Background images dataset [openimages](https://storage.googleapis.com/openimages/web/index.html)
         
    * [ ] Generating all possible (valid) distortions (lighting, cropping, rotations).
        
        * [x] Shifting and scaling with a background image
        * [x] Darkening, brightening, rotations
        * [x] Overlaying semi-transparent noise images
        
    * [ ] Creating a dataset with multiple objects per image (for object detection)
    * [ ] Dataset visualization

2) Neural Network Training

    * [ ] Classifier
    
        * [ ] Based on pre-trained models
        
            * [x] Xception
            * [ ] VGG16
            * [ ] VGG19
            * [x] ResNet50
            * [ ] ResNetV2, ResNeXt
            * [x] InceptionV3
            * [x] InceptionResNetV2
            * [x] MobileNet
            * [x] MobileNetV2
            * [x] DenseNet
            * [x] NASNet
            
        * [ ] Custom architecture
        
        * [ ] Comparing trained models on the [<b>GTSRB</b>](http://benchmark.ini.rub.de/?section=gtsrb&subsection=dataset) and [<b>DorZnaki</b>](http://www.artpatch.ru/dorznaki.html) datasets  
        
    * [ ] Detection and localization
    
        * [ ] YOLO detection
        
        * [ ] Detection using filters and shape extraction
        
        * [ ] Recognition of all signs and sign absence using a simplified neural network. 
        Possibly estimating the sign group and its importance from simple features. 
        
    * [ ] Porting to a real-time system
    
    
#### Environment
   
   * HomeBrew - https://brew.sh/index_ru
   * ImageMagic - http://www.imagemagick.org/script/download.php
   * ghostscript - https://github.com/delphian/drupal-convert-file/wiki/Installing-ImageMagick-on-Mac-OSX-for-PHP-and-MAMP
   * Python 3 
   * TensorFlow



### References
* http://benchmark.ini.rub.de/?section=gtsrb&subsection=dataset
* https://habr.com/company/newprolab/blog/339484/
* http://yann.lecun.com/exdb/publis/pdf/sermanet-ijcnn-11.pdf
* https://habr.com/post/163663/
* https://habr.com/post/142818/
* https://habr.com/company/newprolab/blog/334618/
* Check out https://gym.openai.com
* GOST R 52290-2004 (Russian traffic sign standard)
* http://www.artpatch.ru/dorznaki.html
* https://habr.com/company/newprolab/blog/334618/
* http://www.chioka.in/class-imbalance-problem/
* http://www.image-net.org
* https://keras.io/applications/
* http://yann.lecun.com/exdb/publis/index.html
