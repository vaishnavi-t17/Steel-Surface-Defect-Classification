# Steel-Surface-Defect-Classification

&#x20;# Steel Surface Defect Classification



A computer vision project exploring machine learning, deep learning and image classification using steel surface defects.



\## About the Project



Identifying defects on steel surfaces is an important part of quality inspection in manufacturing. This project explores how computer vision can be used to classify these defects and how different machine learning approaches perform when image quality changes.



The project compares a traditional Support Vector Machine (SVM) using Histogram of Oriented Gradients (HOG) features with a Convolutional Neural Network (CNN).



After evaluating the initial models, further experiments were carried out using data augmentation and an improved CNN architecture to study whether the models could perform better under noisy image conditions.



An interactive application was also developed using Gradio to make the trained models easier to access and experiment with.



\## Dataset



The NEU Surface Defect Classification (NEU-CLS) dataset was used for this project. It contains 1,800 grayscale images belonging to six defect categories.



| Defect Category | Number of Images |

|---|---:|

| Crazing | 300 |

| Inclusion | 300 |

| Patches | 300 |

| Pitted Surface | 300 |

| Rolled-in Scale | 300 |

| Scratches | 300 |

| Total | 1,800 |



All images were resized to 128 x 128 pixels and normalised before training.



The dataset was divided into training, validation and testing sets using a stratified split.



| Dataset | Images | Percentage |

|---|---:|---:|

| Training | 1,260 | 70% |

| Validation | 270 | 15% |

| Testing | 270 | 15% |



\## Project Workflow



1\. Load and explore the dataset.

2\. Preprocess images and encode class labels.

3\. Extract HOG features for SVM classification.

4\. Train and evaluate the initial CNN.

5\. Introduce Gaussian noise to the test images.

6\. Experiment with augmentation and an improved CNN.

7\. Compare model performance.

8\. Save the trained models and build an interactive application.



\## Models and Experiments



\### Support Vector Machine (SVM)



HOG was used to extract features representing the texture and gradient information present in the images. These features were then used to train an SVM classifier.



\### Convolutional Neural Network (CNN)



Unlike the SVM, the CNN learns features directly from the image pixels. The network uses convolutional layers, activation functions, pooling layers and fully connected layers to classify images.



\### Model Improvement



The initial experiments showed that both models experienced a considerable reduction in accuracy when noise was introduced.



To explore this problem further, an augmented SVM and an improved CNN were trained and evaluated. The improved CNN performed considerably better under the simulated noisy conditions.



\## Results



| Model | Clean Accuracy | Noisy Accuracy |

|---|---:|---:|

| Original SVM | 85.19% | 18.15% |

| Original CNN | 80.74% | 28.52% |

| Augmented SVM | 84.81% | 19.26% |

| Improved CNN | 94.07% | 90.74% |



The improved CNN achieved the highest accuracy in both experiments. Its accuracy decreased by only 3.33 percentage points after noise was introduced.



One interesting observation was that augmentation alone did not substantially improve the SVM's performance. This provided an opportunity to explore the differences between manually extracted features and features learned through a neural network.



The results are exploratory, as the model improvements were developed after examining the initial test results. Further evaluation on an independent dataset would be necessary to confirm these findings.



Detailed classification reports, confusion matrices, training curves and performance comparisons are available in the Jupyter Notebook.



\## Interactive Application



The Gradio application allows users to upload a steel surface image and compare predictions from the SVM and improved CNN.



The application displays:



\- SVM prediction

\- CNN prediction

\- CNN confidence percentage

\- Agreement between the two models

\- Performance comparison of all four models



When the models produce different predictions, the application recommends manual review.



\### Application Preview



!\[Application Dashboard](screenshots/01\_application\_dashboard.png)



\## Technologies Used



\- Python

\- NumPy

\- Pandas

\- OpenCV

\- Scikit-learn

\- Scikit-image

\- PyTorch

\- Matplotlib

\- Gradio

\- Joblib

\- Jupyter Notebook

\- Git LFS



\## Mathematical and Programming Concepts



The project brings together several concepts from scientific programming and computer vision, including:



\- Matrix and array operations

\- Image gradients and feature vectors

\- Gaussian noise and probability distributions

\- Convolution and pooling operations

\- Softmax and classification probabilities

\- Gradient-based optimisation

\- Precision, recall and F1-score

\- Modular Python programming



\## Repository Structure



```text

Steel-Surface-Defect-Classification/

|

|-- Steel\_Surface\_Defect\_Classification.ipynb

|-- app.py

|-- requirements.txt

|-- README.md

|-- .gitignore

|-- .gitattributes

|

|-- models/

|   |-- svm\_model.pkl

|   |-- augmented\_svm\_model.pkl

|   |-- cnn\_model.pth

|   |-- improved\_cnn\_model.pth

|   |-- label\_encoder.pkl

|

|-- screenshots/

&#x20;   |-- 01\_application\_dashboard.png

```



\## Running the Project



The project was developed using Python 3.11.



\### 1. Clone the repository



Make sure Git and Git LFS are installed.



```bash

git lfs install

git clone https://github.com/vaishnavi-t17/Steel-Surface-Defect-Classification.git

cd Steel-Surface-Defect-Classification

git lfs pull

```



\### 2. Create a Python environment



```bash

conda create -n steel\_cv python=3.11

conda activate steel\_cv

```



\### 3. Install the required libraries



```bash

pip install -r requirements.txt

```



\### 4. Launch the application



```bash

python app.py

```



Open the local URL displayed in the terminal.



The application loads the saved models directly, so retraining is not required. Only load model files from trusted sources.



\## Running the Notebook



The Jupyter Notebook contains the complete experimental workflow, from dataset preprocessing to model evaluation.



The NEU-CLS dataset must be obtained separately from its original provider or an authorised source and placed in the following directory:



```text

NEU-CLS/

&#x20;   NEU-CLS/

&#x20;       Dataset image files

```



Install Jupyter Notebook if necessary:



```bash

pip install notebook

```



Start Jupyter Notebook:



```bash

jupyter notebook

```



Open `Steel\_Surface\_Defect\_Classification.ipynb`.



External image experiments require separately obtained images and can be skipped when reproducing the main dataset experiments.



\## Limitations and Future Work



Although the improved CNN performed well on the dataset, predictions on external images were not always reliable. This highlights the difficulty of applying a model trained on a specific dataset to unfamiliar images.



Model confidence and agreement should not be treated as guarantees of correct classification.



The application is intended for learning and experimentation rather than industrial deployment.



\## Development Note



This project was completed as a learning exercise to explore computer vision and scientific programming.



\## Author



\*\*Vaishnavi Thyagaraju\*\*



Information Science and Engineering  

Vemana Institute of Technology, Bengaluru, India



\[GitHub Profile](https://github.com/vaishnavi-t17)



