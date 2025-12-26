# Gender Classification AI 🧑‍🤝‍🧑

A deep learning-based gender classification system using facial images. The model uses **transfer learning with Xception** and achieves **98% validation accuracy**, 
with **MTCNN** integrated for robust face detection. It is optimized for real-time predictions and production-ready applications.

---

## How the Model is Trained

The model is trained on two diverse facial datasets. The first dataset contains 47,009 training images and 11,649 validation images, 
while the second dataset contains 160,000 training images and 22,598 validation images. Both datasets are organized in folders by class (Male/Female) 
for automatic labeling during training.

Faces are detected using **MTCNN** before feeding images to the network, ensuring only facial regions are used. Images are resized to **249×249 pixels**, 
rescaled (1./255), and augmented with horizontal flips, rotations, shear, zoom, and width/height shifts to improve generalization and handle variations in pose,
lighting, and facial expressions.

The architecture is based on **Xception pretrained on ImageNet**, with custom layers added on top.

All Xception layers are **fine-tuned** for gender classification. The model is trained using the **Adam optimizer** (learning rate = 0.0001), 
**binary cross-entropy loss**, and evaluated with **accuracy, precision, and recall** metrics. Training uses a batch size of 32 for the first dataset and 64 for the second,
running for 50+ epochs with **early stopping**. Additional **callbacks** like ModelCheckpoint and ReduceLROnPlateau are used to save the best model and adjust the learning
rate dynamically.

The model is trained on an **NVIDIA RTX 3050 GPU** (compatible with Google Colab T4) with at least 8GB RAM. After training, it achieves approximately **99% training accuracy** 
and **98% validation accuracy**, with precision, recall, and F1-scores all above 97%.

To use the model, install dependencies with `pip install -r requirements.txt`, load the trained model using Keras, detect faces with MTCNN, and run predictions. GPU is 
recommended for real-time inference. This combination of robust face detection, diverse datasets, data augmentation, and transfer learning ensures high performance and
generalization across demographics.


