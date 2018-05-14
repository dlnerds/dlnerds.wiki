# Lesson 1 Comments
Just wanted to record this about the model that FastAI builds for Lesson 1 Dogs and Cats - they don't just replace the fully connected layer at end with 2 outs, they add a bunch of other layers to the end of the ResNet34 or Resnet18 layers.  This is what I saw in FastAI's replacement of the fully connected layer - they have replaced the AveragePool2D of the Resnet model with a AdaptiveConcatPool2d.  The use of the AdaptiveConcatPool2d allows them to send even lower size images through the network.  If you send an image less than 100x100 to the Resnet18 model, it will fail as the AveragePool2D will complain that the input is too small because it has a kernel size of 7 with stride 1.

(8): AdaptiveConcatPool2d(
    (ap): AdaptiveAvgPool2d(output_size=(1, 1))
    (mp): AdaptiveMaxPool2d(output_size=(1, 1))
  )

  (9): Flatten()

  (10): BatchNorm1d(1024, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)

  (11): Dropout(p=0.25)

  (12): Linear(in_features=1024, out_features=512, bias=True)

  (13): ReLU()

  (14): BatchNorm1d(512, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)

  (15): Dropout(p=0.5)

  (16): Linear(in_features=512, out_features=2, bias=True)

  (17): LogSoftmax()
)

