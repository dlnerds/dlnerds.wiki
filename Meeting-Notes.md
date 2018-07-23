# Meeting 1: 2018-04-30

* Meet and Greet
* Go through [Lesson 1][1] on [Google Colaboratory][2].  
    _We got approximately half way through.  We stopped at the section titled: "Define the Training Model using the Trainer class"_

# Meeting 2: 2018-05-07

* Administrative Details:
    * Discussion about possible alternative meeting locations
    * Enroll members into the dlnerds organization
* Continue on with [Lesson 1][1]
  * Discussion about the need to restart the kernel for upgrading Pillow.  
    
    _A possible workaround is described on [Stackoverflow: "AttributeError: module 'PIL.Image' has no attribute 'register_extensions'"][3]_
  * Discussion about downloading and uploading jupyter notebooks and data on [Google Colaboratory][2].
    
    _There is [Google Colaboratory documentation][4] about uploading and accessing external data._
    
    The following code will mount google drive into your notebook
    ```python
    # put the following in a jupyter notebook cell
    !apt-get install -y -qq software-properties-common python-software-properties module-init-tools
    !add-apt-repository -y ppa:alessandro-strada/ppa 2>&1 > /dev/null
    !apt-get update -qq 2>&1 > /dev/null
    !apt-get -y install -qq google-drive-ocamlfuse fuse
    
    from google.colab import auth
    auth.authenticate_user()
    from oauth2client.client import GoogleCredentials
    creds = GoogleCredentials.get_application_default() 
    import getpass

    !google-drive-ocamlfuse -headless -id={creds.client_id} -secret={creds.client_secret} < /dev/null 2>&1 | grep URL
    vcode = getpass.getpass()
    !echo {vcode} | google-drive-ocamlfuse -headless -id={creds.client_id} -secret={creds.client_secret}

    # this is in another juypter cell
    !mkdir -p drive
    !google-drive-ocamlfuse drive
    ```
     
    * Finish up on Ants vs. Bees
    * Dogs vs. Cats
      
      Discussion about schedulers & learning rates 

# Meeting 3: 2018-05-14

# Meeting 4: 2018-06-04

* David presented his edition of lesson 2 with his utility library `sconce`.  See [lesson_2_planet.ipynb][5]. 

# Meeting 5: 2018-06-12
* We went through David's planet dataset notebook.  Noted that the loss function used was binary cross entropy - not the MultiLabelSoftMarginLoss() in Pytorch.  Did not use the Dihedral transformation that FastAI uses.  Couldn't get the level of accuracy that FastAI got on this dataset.  submission to Kaggle gets to around 270th place among 1000 competitors.  Asked the other members to try out David's notebook with different changes to optimizer, transformation, learning rate scheduling to see if they can get better results.
* Talked about the various optimizer functions like Adam, SGD, Adagrad etc.  Momentum just uses the exponentially weighted running average of the gradient instead of it's instantaneous value.  Adam is momentum, then dividing the learning rate by the "RMS" of the gradient.  I put quotes around it, because the "mean" part of the RMS is, again, the exponentially weighted running average.  The intuitive explanation is that the RMS is high when the gradients have a lot of variability over time, so dividing by that makes Adam take smaller steps when the gradient is fluctuating a lot, and big steps when the loss surface is very smooth.
* We also talked about how Adam is wrongly implemented in terms of its decay rate in almost all of the DL libraries - Jeremy talks about that.  So you either use Adam with zero decay rate or just use SGD with momentum.  David mentioned that there is an open ticket at Pytorch to correct Adam but the ticket is still open.  The original Adam paper had a mistake in its formula and everybody implemented the original paper without questioning it.   You may get worser results using Adam with a decay rate.

# Meeting 8: 7/16/2018
* Talked about RNNs using FastAI Lesson 6 notebook.  Develop the RNN from scratch, then use the RNN, GRU and LSTM module of Pytorch.  
* Sharing my Notes on the Notebook:
* Jeremy starts with a simple 3 character model where in the RNN takes the 3 characters and tries to predict the next character. In this case, you build your dataset as three character set with the 4th character as y, move one more character and do the same thing. This is ok for initial learning but you are feeding the same characters multiple times to the neural net. The better way is to take say first four characters and make y as multiple output. y will represent four characters that is moved one sequence step. Then skip the four characters and start with the next 4 characters and do the same thing. This way, you are only feeding the characters once to the neural net. This took me some time to understand. Also the way the pytorch RNN works, the batch size should be second rank, not the first rank like for torchvision. So you will have (8,64) matrix where 8 represents 8 character long RNN. Usually in torchvision, the batch num will be the first rank. Since it is multi output, you need to use the NLL_LOSS carefully. Understanding the whole RNN structure took some time. RNN works basically by taking in one character at a time through a linear layer and the output from the linear layer is combined with the next character, sent through the linear layer again, repeating this process again and again for the number of bptt. You are using the same weights of the linear layer to keep this loop going. At the end, you are trying to predict the next character at the end of the bptt characters. The linear layer has a 512 hidden outputs. I am not sure how the back prop gradient works in a RNN. At the end of every RNN loop, Jeremy is detaching the hidden layer and says this helps in not building too much history on the hidden layer h - easier for back prop to work. Rahter than putting 4 characters as one input and the 5th character as a output, you are building the network one character at a time. This makes the network remember the order in which the character comes in.

* Made a few more runs on the RNN model starting from scratch - see RNN-test1 notebook. The RNN, GRU, LSTM do the looping of characters automatically. They keep track of the output from each loop - if you have 8 back propagation in time, then there are 8 output arrays and one hidden layer output at the end. Each of the output array contains prediction of the next character from each loop. So if you start with a character list like 'for thos' and the actual target is 'or those', the RNN loop will produce 8 outputs that predicts the next character after 'f', 'o', 'r' etc. In the Loss function you are comparing how well the RNN is predicting the 'or those' from 'for thos'. The input is 8 characters long and the output is 8 characters long that is stepped up by one character. You are comparing the 8 character prediction (one character from each output array of the RNN loop) with the 8 character target. The next set of input start at the 9th character.
    
[1]: https://github.com/dlnerds/dlnerds/blob/master/Lesson1.ipynb
[2]: https://colab.research.google.com/notebooks/welcome.ipynb#recent=true
[3]: https://stackoverflow.com/questions/48547660/attributeerror-module-pil-image-has-no-attribute-register-extensions
[4]: https://colab.research.google.com/notebook#fileId=/v2/external/notebooks/io.ipynb&scrollTo=jRQ5_yMcqJiV

[5]: https://github.com/davidlmorton/fastai-course-sconce/blob/master/lesson_2_planet.ipynb