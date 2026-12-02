# AutoPilot

Master's thesis graduation project


## Tasks:
* [ ] [Traffic sign recognition](RoadSign)
* [ ] Road lane marking recognition
* [ ] Object recognition: cars, people, obstacles
* [ ] License plate recognition
* [ ] Audio signal recognition
* [ ] Traffic officer gesture recognition



#### Additional Tasks:
* [ ] Performance optimization using video streams
* [ ] Testing in a game engine
* [ ] Voice control

## Entry Points

 * [RoadSign/createDataSetOnPatters.py](RoadSign/start_createDataSetOnPatters.py) - generating image datasets for training 
 
 * [RoadSign/explorationDataAnalys.py](RoadSign/explorationDataAnalys.py) - analytics for generated images
 
 * [ImageNetModels/start_test_all_models.py](ImageNetModels/start_test_all_models.py) - comparing pre-trained models on standard images
         
 * [RoadSign/start_to_train_sign_recognation.py](RoadSign/start_to_train_sign_recognation.py)
     <b>Run:</b>
     
            >> cd <dir>/RoadSign
            >> python start_to_train_sign_recognation.py
            >> tensorboard --logdir=log/tensorboard 
        
     then open: [http://localhost:6006](http://localhost:6006) 


## Environment
    
  * https://pypi.org/project/transliterate/  
       
## License
```
Copyright (c) 2019 Andrey Kuzubov
```     
