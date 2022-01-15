# Topic: Classification of respiratory diseases using Convolutional Neural Network
#### 1. Name: Mir Sadia Afrin - ID: 1712366642
#### 2. Name: Jushraf Rahman - ID: 1812901042
#### Course: CSE499B
#### Section: 12
#### Date: 29.12.2021
#### Fall 2021
### Submitted To: Dr. Mohammad Ashrafuzzaman Khan
***

## Problem analysis:
### What was the Problem:
* #### To classify respiratory diseases from a dataset containing 920 audio recordings of breathing sound
### Why was it difficult:
* #### Dataset contained both Tabular data and Audio data.
* #### Difficult to combine both.
* #### Small Dataset
* #### Lack of computational power
### How did we address those:
* #### We converted audio files to image data (MFCC).
* #### We fed them as input to our CNN and VGG16 models.
* #### We used Google Colab to handle the computation.
***

## Related works:
* #### _Lung Disease Classification using Deep Convolutional Neural Network_
* #### _LungBRN: A Smart Digital Stethoscope for Detecting Respiratory Disease Using bi-ResNet Deep Learning Algorithm_
* #### _Α Respiratory Sound Database for the Development of Automated Classification_
* #### _Deep learning based respiratory sound analysis for detection of COPD_
* #### _Convolutional neural networks based efficient approach for classification of lung diseases_
### So far Paper 4 had the best accuracy which is 93%.
***

## Data Exploration:

![](https://raw.githubusercontent.com/mirafrinayon/CSE499-Research_Paper-ML/main/Documentation/499B/img/Fig%201%20-%20Disease%20Count.PNG)

Fig: Disease Count

![](https://raw.githubusercontent.com/mirafrinayon/CSE499-Research_Paper-ML/main/Documentation/499B/img/Fig%202%20-%20Demographic%20Table.PNG)

Fig: Demographic Table

![](https://raw.githubusercontent.com/mirafrinayon/CSE499-Research_Paper-ML/main/Documentation/499B/img/Fig%203%20-%20Audio%20File%20Annotation.PNG)

Fig: Audio File Annotation

***

## Pre-Processing:
* #### Feature Extraction and conversion of audio file to spectrogram and MFCC
![](https://raw.githubusercontent.com/mirafrinayon/CSE499-Research_Paper-ML/main/Documentation/499B/img/Fig%204%20-%20%20Audio%20Spectrogram.PNG)

Fig: Audio Spectrogram

![](https://raw.githubusercontent.com/mirafrinayon/CSE499-Research_Paper-ML/main/Documentation/499B/img/Fig%205%20-%20MFCC%20(Mel-frequency%20cepstrum).PNG)

Fig: MFCC (Mel-frequency cepstrum)

* #### Removing least frequent diseases for better distribution.

![](https://raw.githubusercontent.com/mirafrinayon/CSE499-Research_Paper-ML/main/Documentation/499B/img/Fig%206%20-%20Removing%20Diseases.PNG)

***

## Models Used:
* Convolutional Neural Network, VGG16 and ResNET.
***

## Work Division:
#### Jushraf Rahman :
* ##### Mostly in charge of the coding
* ##### Pre-Processing and Model construction of CNN 
* ##### Implemented VGG16 model
#### Mir Sadia Afrin :
* ##### Mostly in charge of the documentation
* ##### Training and Testing of CNN model
* ##### Attempted ResNET50 model
***

## Tools:
1. TensorFlow, Librosa, Keras, scikit-learn, Numpy, Pandas
1. Google Colab
1. Jupyter Notebook
1. Kaggle 
1. Google Scholar
1. Youtube Sources
***

## Unique/original part of the project:
* ### Areas where there is lack of skilled medical staff , a sound classification using our model can provide immediate diagnostic reports.
* ### Help the medically under-served population.
* ### Our model aims to improve the existing architecture by providing better accuracy.
***

## Project Design:

![](https://raw.githubusercontent.com/mirsadiaafrin1712366/CSE499-Research_Paper-ML/main/Documentation/499A/img/Design%20of%20the%20project.png)

Fig: Overall Workflow

***

## Results analysis
#### CNN : After full completion of 250 epochs

#### Training Accuracy : 92 . 9%

#### Testing Accuracy : 86 . 95 %

![](https://raw.githubusercontent.com/mirafrinayon/CSE499-Research_Paper-ML/main/Documentation/499B/img/Fig%207%20-%20ROC%20Curve.PNG)

Fig: ROC Curve

### VGG16 : Completed only 2/100 epochs. Per epoch took approximately 4 hours time.
### Training Accuracy : 83 . 71%.
***