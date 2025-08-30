# My Project

This is a simple Python project.
- main.py → entry point
- app.py → core logic
- creates a ModifiedAlexNet class (a custom variant of AlexNet) and trained it from scratch (random initialization, no pretrained weights).
- Trains the same pretained model (ModifiedAlexNet) to apply mixup, cutmix, and cutout data augmentation techniques
- comaprison between the use of dropout and cutout data augmentation technique indicate that cutout is the best
- Cutout was applied at the same time with cutmix and mixup in parallel to dropout
- use of mixup, cutout, and cutmix each at a time indicated that cutout was the main data augmentation
-  Trains ModifiedAlexNet, a custom implementation of the AlexNet architecture, from scratch on CIFAR-10 and CIFAR-100.