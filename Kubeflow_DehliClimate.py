import kfp
import kfp.components as comp
import kfp.dsl as dsl
import os
from kfp import Client
from kfp.dsl import Input, InputPath, Output, OutputPath, Dataset, Model, component


# S SUDHANVA DESHPANDE 			2022AC05619
# M. SREENIVASA BHARGAVA  		2022ac05661
# ANWARUDDIN BISWAS			2022ac05278
# Parul Arora				 2022ac05131


@dsl.component(base_image='deshpandeatwork/my-library:0.0.1')
def load_data(
    data_set: Output[Dataset],
    num_features: OutputPath(int)

):
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.model_selection import train_test_split
    # from sklearn.preprocessing import StandardScaler
    import os

    os.makedirs(data_set.path, exist_ok=True)

    train_data = pd.read_csv("https://raw.githubusercontent.com/pik1989/FBProphet/main/DailyDelhiClimateTrain.csv")
    test_data = pd.read_csv("https://raw.githubusercontent.com/pik1989/FBProphet/main/DailyDelhiClimateTest.csv")

    # Convert 'date' column to datetime and set it as the index
    train_data['date'] = pd.to_datetime(train_data['date'])
    test_data['date'] = pd.to_datetime(test_data['date'])

    train_data.set_index('date', inplace=True)
    test_data.set_index('date', inplace=True)

    # Adding rolling statistics to the dataset
    train_data['temp_ma7'] = train_data['meantemp'].rolling(window=7).mean()
    train_data['temp_ma30'] = train_data['meantemp'].rolling(window=30).mean()
    train_data['humidity_ma7'] = train_data['humidity'].rolling(window=7).mean()
    train_data['humidity_ma30'] = train_data['humidity'].rolling(window=30).mean()

    test_data['temp_ma7'] = test_data['meantemp'].rolling(window=7).mean()
    test_data['temp_ma30'] = test_data['meantemp'].rolling(window=30).mean()
    test_data['humidity_ma7'] = test_data['humidity'].rolling(window=7).mean()
    test_data['humidity_ma30'] = test_data['humidity'].rolling(window=30).mean()

    # Drop rows with NaN values (due to rolling windows)
    train_data.dropna(inplace=True)
    test_data.dropna(inplace=True)

    # Convert dataframes to numpy arrays before scaling
    train_data = train_data.to_numpy()
    test_data = test_data.to_numpy()

    # Scale the features
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_train_data = scaler.fit_transform(train_data)
    scaled_test_data = scaler.transform(test_data)

    # Re-create the dataset with the new features
    def create_dataset_multifeature(data, time_step=1):
        X, Y = [], []
        for i in range(len(data) - time_step - 1):
            X.append(data[i:(i + time_step), :])  # Select all features
            Y.append(data[i + time_step, 0])  # Assuming the target is the first column (meantemp)
        return np.array(X), np.array(Y)

    time_step = 60
    X_train, Y_train = create_dataset_multifeature(scaled_train_data, time_step)
    X_test, Y_test = create_dataset_multifeature(scaled_test_data, time_step)

    # Reshape input to be [samples, time steps, features] for LSTM
    num_feature = X_train.shape[2]  # This should match the number of features (columns) in the dataset
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], num_feature)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], num_feature)


    with open(num_features, 'w') as f:
        f.write(str(num_feature))

    np.savez(data_set.path+'/time_series.npz', X_train=X_train, y_train=Y_train, X_test=X_test, y_test=Y_test)

    


@dsl.component(base_image='deshpandeatwork/my-library:0.0.1')
def train_model(
    data_set: Input[Dataset],
    model_output: Output[Model],
    lr_rate: float,
    epoch_no: int,
    num_features: int

):
    import pandas as pd
    import numpy as np
    import tensorflow as tf
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.metrics import mean_squared_error
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, LSTM
    import os

    os.makedirs(model_output.path, exist_ok=True)   
    print("Model training...")
    
    parameters = {
        "lr":lr_rate,
        "epochs":epoch_no,
        "data_path":data_set.path,
        "num_feature":num_features
    }

    def model_training(parameters):
        import numpy as np
        # import pandas as pd
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, LSTM


        num_features = parameters['num_feature']
        data_path = parameters["data_path"]+'/time_series.npz'
        data = np.load(data_path)
        X_train, y_train = data['X_train'], data['y_train']
        time_step = 60

        # Define the LSTM model with modified hyperparameters
        model = Sequential()
        model.add(LSTM(units=100, return_sequences=True, input_shape=(time_step, num_features)))
        model.add(LSTM(units=100, return_sequences=False))
        model.add(Dense(units=50))
        model.add(Dense(units=1))

        # Compile the model with a modified learning rate
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=parameters['lr']), loss='mean_squared_error')

        # Train the model with a larger batch size and more epochs
        history_mlp = model.fit(X_train, y_train, batch_size=32, epochs=parameters['epochs'])
        
        return history_mlp,model



    history, model = model_training(parameters=parameters)


    # Debug statement to check the model path
    print(f"Saving model to {model_output.path}")
    
    
    # Save the model to the specified output path
    model.save(model_output.path+'/time_model.h5')




@dsl.component(base_image='deshpandeatwork/my-library:0.0.1',
               packages_to_install=['kubeflow-katib==0.17.0','pandas'])
def model_hyper(
    learn_rt: OutputPath(float),
    epoc_no: OutputPath(int)
):
    import kubeflow.katib as katib
    import time
    import pandas as pd
    import numpy as np
    import tensorflow as tf
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.metrics import mean_squared_error
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, LSTM
  
    print("Model training...")

    parameters = {
        "lr":katib.search.double(min=0.1, max=0.2),
        "epochs":katib.search.int(min=3, max=5)
    }

    

    def model_training(parameters):
        import pandas as pd
        import numpy as np
        import tensorflow as tf
        from sklearn.preprocessing import MinMaxScaler
        from sklearn.metrics import mean_squared_error
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, LSTM

        # data_df = parameters['data_path']
        learning_rate = float(parameters['lr'])
        epoc = int(parameters['epochs'])

        # Load the datasets
        train_data = pd.read_csv("https://raw.githubusercontent.com/pik1989/FBProphet/main/DailyDelhiClimateTrain.csv")
        test_data = pd.read_csv("https://raw.githubusercontent.com/pik1989/FBProphet/main/DailyDelhiClimateTest.csv")

        # Convert 'date' column to datetime and set it as the index
        train_data['date'] = pd.to_datetime(train_data['date'])
        test_data['date'] = pd.to_datetime(test_data['date'])

        train_data.set_index('date', inplace=True)
        test_data.set_index('date', inplace=True)

        # Adding rolling statistics to the dataset
        train_data['temp_ma7'] = train_data['meantemp'].rolling(window=7).mean()
        train_data['temp_ma30'] = train_data['meantemp'].rolling(window=30).mean()
        train_data['humidity_ma7'] = train_data['humidity'].rolling(window=7).mean()
        train_data['humidity_ma30'] = train_data['humidity'].rolling(window=30).mean()

        test_data['temp_ma7'] = test_data['meantemp'].rolling(window=7).mean()
        test_data['temp_ma30'] = test_data['meantemp'].rolling(window=30).mean()
        test_data['humidity_ma7'] = test_data['humidity'].rolling(window=7).mean()
        test_data['humidity_ma30'] = test_data['humidity'].rolling(window=30).mean()

        # Drop rows with NaN values (due to rolling windows)
        train_data.dropna(inplace=True)
        test_data.dropna(inplace=True)

        # Convert dataframes to numpy arrays before scaling
        train_data = train_data.to_numpy()
        test_data = test_data.to_numpy()

        # Scale the features
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_train_data = scaler.fit_transform(train_data)
        scaled_test_data = scaler.transform(test_data)

        # Re-create the dataset with the new features
        def create_dataset_multifeature(data, time_step=1):
            X, Y = [], []
            for i in range(len(data) - time_step - 1):
                X.append(data[i:(i + time_step), :])  # Select all features
                Y.append(data[i + time_step, 0])  # Assuming the target is the first column (meantemp)
            return np.array(X), np.array(Y)

        time_step = 60
        X_train, Y_train = create_dataset_multifeature(scaled_train_data, time_step)
        X_test, Y_test = create_dataset_multifeature(scaled_test_data, time_step)

        # Reshape input to be [samples, time steps, features] for LSTM
        num_features = X_train.shape[2]  # This should match the number of features (columns) in the dataset
        X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], num_features)
        X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], num_features)

        # Define the LSTM model with modified hyperparameters
        model = Sequential()
        model.add(LSTM(units=100, return_sequences=True, input_shape=(time_step, num_features)))
        model.add(LSTM(units=100, return_sequences=False))
        model.add(Dense(units=50))
        model.add(Dense(units=1))

        # Compile the model with a modified learning rate
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate), loss='mean_squared_error', metrics=['mean_squared_error'])

        history_mlp = model.fit(X_train, Y_train, batch_size=32, epochs=epoc,validation_split=0.2)
       
        

  

        val_mse = history_mlp.history['val_mean_squared_error']
        # for ep in range(len(val_precision)):
        print(f"mse={val_mse[-1]}")


    katib_client = katib.KatibClient(namespace="kubeflow-user-example-com")
    name = "time-series-experiment-1"
    katib_client.tune(
        name=name,
        objective=model_training,
        parameters=parameters,
        objective_metric_name="mse",
        max_trial_count=4,
        resources_per_trial={"cpu": "2"},
        base_image='deshpandeatwork/my-library:0.0.1'
    )



    status = katib_client.is_experiment_succeeded("time-series-experiment-1")
    print(f"Katib Experiment is Succeeded: {status}\n")
    while not status:
        status = katib_client.is_experiment_succeeded("time-series-experiment-1")
        print(f"Katib Experiment is Succeeded: {status}\n")
        if not status:
            print("Waiting for Katib Experiment to complete...")
            time.sleep(60)  # Wait for 60 seconds before checking again

    best_hps = katib_client.get_optimal_hyperparameters("time-series-experiment-1")

    if best_hps is not None:
        print("Current Optimal Trial\n")
        print(best_hps)

        # Save the best hyperparameters to the output file
        for hp in best_hps.parameter_assignments:
            if hp.name == "lr":
                lr_rate = hp.value
            else:
                epoch_no = hp.value

    with open(learn_rt, 'w') as f:
        f.write(lr_rate)

    with open(epoc_no, 'w') as f:
        f.write(epoch_no)




@dsl.component(base_image='deshpandeatwork/my-library:0.0.1',
               packages_to_install=['kserve==0.13.1','kubernetes==26.1.0']) #'ray[serve]==2.6.3','kfserving==0.6.1'
def model_serv(
    model_input: Input[Model]
):
    from kubernetes import client 
    from kserve import KServeClient
    from kserve import constants
    from kserve import utils
    from kserve import V1beta1InferenceService
    from kserve import V1beta1InferenceServiceSpec
    from kserve import V1beta1PredictorSpec
    from kserve import V1beta1SKLearnSpec

    from datetime import datetime
    import os

    namespace = "kubeflow-user-example-com"
    now = datetime.now()
    v = now.strftime("%Y-%m-%d--%H-%M-%S")


    name='time-series-data'
    kserve_version='v1beta1'
    api_version = constants.KSERVE_GROUP + '/' + kserve_version

    isvc = V1beta1InferenceService(api_version=api_version,
                                kind=constants.KSERVE_KIND,
                                metadata=client.V1ObjectMeta(
                                    name=name, namespace=namespace, annotations={'sidecar.istio.io/inject':'false'}),
                                spec=V1beta1InferenceServiceSpec(
                                predictor=V1beta1PredictorSpec(
                                sklearn=(V1beta1SKLearnSpec(
                                    storage_uri="s3://"+model_input.path))))
    )

    KServe = KServeClient()
    KServe.create(isvc)




@dsl.component(base_image='deshpandeatwork/my-library:0.0.1')
def evaluate_model(
    data_set: Input[Dataset],
    model: Input[Model]
):
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    from sklearn.metrics import mean_squared_error


    print("loading the dataset")
    data_path = data_set.path+'/time_series.npz'
    data = np.load(data_path)
    X_test, y_test = data['X_test'], data['y_test']
    X_train, y_train = data['X_test'], data['y_test']



    print("loading the model")
    loaded_model = tf.keras.models.load_model(model.path+"/time_model.h5")

    print("Predicting the Model")    
    y_pred = loaded_model.predict(X_test)

    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print(f"Test RMSE: {test_rmse}")


@dsl.pipeline(
    name='Time Series Training',
    description='A pipeline for loading, training, and evaluating models on the time series dataset'
)
def time_series_pipeline(
):
    # Load and preprocess data
    load_data_task = load_data()

    # hyper the model
    model_hyper_task = model_hyper(
    )#.set_caching_options(False)

    
    # Train the model
    train_model_task = train_model(
        data_set=load_data_task.outputs['data_set'],
        lr_rate=model_hyper_task.outputs['learn_rt'],
        epoch_no=model_hyper_task.outputs['epoc_no'],
        num_features=load_data_task.outputs['num_features']
    )

    evaluate_model_task = evaluate_model(
        data_set=load_data_task.outputs['data_set'],
        model=train_model_task.outputs['model_output']
    )


    mode_serve_task=model_serv(
        model_input=train_model_task.outputs['model_output']
    )
    # model_hyper_task.after(load_data_task)

if __name__ == '__main__':


    kfp.compiler.Compiler().compile(time_series_pipeline, 'Assignment_time.yaml')
