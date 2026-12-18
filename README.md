# Flow Matching Wildfire Spread Surrogate Model
Repository for flow matching-based wildfire spread surrogate model described in the article "Probabilistic Forecasting of Localized Wildfire Spread Based on Conditional Flow Matching" (https://doi.org/10.48550/arXiv.2603.26975).

<img width="6782" height="4486" alt="training_data_figure_surrogate_model copy" src="https://github.com/user-attachments/assets/31495d0e-f981-417a-af05-d5ae9dc77482" />

## Collecting datasets and pretrained model
The datasets and pretrained model checkpoint used to generate the results in the associated manuscript are located at: https://doi.org/10.5281/zenodo.19599116

Download datasets and place them in the directory datasets/wildfire_surrogate_datasets/

Download pretrained model checkpoint, checkpoint_45000.pth, and place it in the directory exps/logs/wildfire_surrogate_pretrained/

## Conda environment
A conda environment for running the codes in this repository can be created from the file SiT_environment.yml located in assets/

## Training model
For training the model, first activate the conda environment. Training can then be initialized by running the line: python main.py --config wildfire_surrogate.yml --doc <log_directory> --ni

The argument passed using --config specifies the config file located in configs/ to be utilized for training. configs/wildfire_surrogate.yml contains the configuration used in this work. --doc specified the directory in exps/logs/ where outputs from model training will be saved. --ni indicated no interaction and is suitable for a Slurm job launcher. To resume training from the last training checkpoint add --resume_training to this line. 

## Sampling
To run sampling, activate the conda environment and then run the line: python main.py --sample --config wildfire_surrogate.yml --doc wildfire_surrogate_pretrained --ni --i <sampling_output_directory> --val_file datasets/wildfire_surrogate_datasets/<validation_file.npy>

--sample indicates to run in the sampling mode. --config specifies the config file to use for sampling. --doc specifies the directory in exps/logs/ from which the model state should be loaded. -i is used to specify the directory in exps/image_samples/ where sampling results should be saved. --val_file is where the location of the .npy file containing the input conditions for which to generate samples is located; in datasets/\_\_init\_\_.py the location of training, testing, and validation files are also specified. If passed in the line above, the file specified by --val_file will be used in place of the validation file specified in datasets/\_\_init\_\_.py.

## Recursive sampling
To run sampling in the recursive mode, replace --sample with --sample_recursive in the line used for sampling above and provide a properly formatted input .npy file, such as those provided at: https://doi.org/10.5281/zenodo.19599116. Outputs will be saved in the directory exps/image_samples_recursive/ in a folder specified by the string passed using --i.

## Config file 
Model training and sampling configuration is specified in .yml files in the configs/ directory. configs/wildfire_surrogate.yml contains a starting configuration following what was used to generate the results presented in https://doi.org/10.48550/arXiv.2603.26975.
