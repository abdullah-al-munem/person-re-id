import os
import yaml
from test_model import test_model

class DictToObject:
    def __init__(self, dictionary):
        for key, value in dictionary.items():
            setattr(self, key, value)

def evaluate_model_performance(name,  data_dir, save_path):
    # name = 'initial_train_ft_ResNet50'
    # data_dir = '/home/munem/codes/person_re_id/Market/pytorch'

    model_saved_dir = os.path.join('./model',name)

    with open('%s/opts.yaml'%model_saved_dir, "r") as file:
        opt_data = yaml.safe_load(file)

    opt_data['test_dir'] = data_dir
    opt_data['ms'] = '1'
    opt_data['batchsize'] = 256
    opt_data = DictToObject(opt_data)

    # save_path = 'checkpoint/net_0.pth'
    test_model(opt_data, save_path)

if __name__ == "__main__":
    name = 'initial_train_ft_ResNet50'
    data_dir = '/home/munem/codes/person_re_id/Market/pytorch'
    save_path = 'checkpoint/net_0.pth'

    evaluate_model_performance(name,  data_dir, save_path)

