# Learning Agents Assignment (Pattern Recognition)

Note: The user must have Python already installed on their local machine in order for the program script to run.

This script has a number of libraries that are needed for it to work. They are listed in `requirements.txt`.

This assignment is a program that uses a pattern recognition neural network in order to recognize handwritten digits (0 - 9). The provided data was downloaded from `https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits-orig.windep.Z` and extracted using 7-Zip on a Windows machine.

Per the assignment document, "the data file contains 1797 instances from 43 writers. The data is prepared by NIST to extract normalized bitmaps of handwritten digits from a preprinted form."

--------------------------------
## How to execute:
* Clone this repo from GitHub using `git clone https://github.com/emirick72/CS-580_Learning_Agents_Asst.git`
* `cd` into the repo on your machine (`cd CS-580_Learning_Agents_Asst`)
* Command to process the raw data into `inputs.csv` and `targets.csv`: `python src/encode.py`
* Command to train the neural network with 10, 100, and 500 hidden nodes: `python src/train.py`