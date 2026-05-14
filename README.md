Deployed app link: https://ewaaaaaaann-py-final-app-tb3rao.streamlit.app/

# Matrix Transformation Classifier

I built a small Streamlit app that classifies different transformations in a 12x12 grid. My goal was originally to train a model on the 64x64 interactive games of arc-agi-v3 but that proved to be too big of a task. I pivoted to this as my final project as a way to try something more realistic: training a machine learning model to classify transformations on a grid.

# Dataset
The training dataset is synthetically generated in `model.py`.

Each generated sample includes:
  - a `12 x 12` before grid
  - a `12 x 12` after grid
  - a transformation class label

The synthetic dataset is balanced across categories. The app trains and tests on different examples to create a train/test split. When the app starts it is trained on these labeled before and after examples. Its goal is to predict the class of transformation it is looking at for each example. 

There are seven classes of transformation: `translate`, `recolor`, `reflect`, `rotate`, `grow`, `erase`, and `fill`. 

I used synthetic data because I wanted the app to be more like a proof of concept and experiment than an applied project to the real world.

# Model
The model is a supervised `RandomForestClassifier` from `scikit-learn`. I chose this because it is lightweight and trains quickly on the fly. I was having trouble with other models taking long to download and not being as flexible. This model also is great for this type of numeric feature classification task. The features I fed the model to train it include: flattened grid values, cell-by-cell differences, changed-cell masks, and color histograms. The model is trained when the app starts (and you can see it happens very fast). The app displays the held-out accuracy % of the model to give an idea of how accurate the training made it. 

# UX
The user clicks "Generate Example" to create a new transformation which the trained model then attempts to classify. The app then displays if the model's classification was "correct" or "wrong". It should be correct approximately the % of time the held-out accuracy displays.

# Reflection
I really struggled trying to use the arc-agi API and train a model on their games. This is because they are testing the frontier of this technology and I may have gotten a little ahead of myself. I learned that sometimes it is better to take a step back and focus on one thing to visualize and demonstrate that a machine can learn. I decided to do these grid transformations because it is a sliver of the problem space that I noticed when playing arc-agi-3 games and I found it interesting to visualize a simple classification for this. The challenge and lesson here was that even a simple idea can get very complex, and when trying to attack a difficult benchmark like arc-agi you must start from the very basics. 

# Limitations
This is obviously a very limited model. Being trained from scratch it has only ever seen the seven transformation classes included in our data generation. Any transformations outside of this would likely make the model start guessing randomly. I think this highlights the key difficulty with machine learning: A model is only as good as its training data. We have not yet figured out how to make models that can consistently generalize outside of their training data very well. This work I think highlights that limitation, and gives me something to think about.

# Future Work
If I was to keep working on this project, I think it could be cool to have a way for the user to input their own custom transformations and watch how the model classifies those. This would take some work on the UI to make it feel interactive and intuitive. Another thing I could do is try to generate a more complex dataset/problem space and use something else like a deep neural network or a CNN to try and classify more elaborate and niche matrix transformation types. 
