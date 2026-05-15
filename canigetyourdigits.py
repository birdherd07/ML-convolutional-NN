import keras
from keras import layers
from keras.layers import Dense
import csv
import numpy

prompt = '> '
keep_running = True
classifications = 10
model = ''

#Get test data and run a loaded or created model.
def run_model():
    print("Enter the location of the test data file.")
    location = input(prompt)
    try:
        with open(location, 'r') as file:
            print("Test data found.")

            test_data = []
            test_labels = []
            predicted_labels = []
            data = csv.reader(file)
            for line in data:
                try:
                    float_data = [float(x) for x in line]
                    current_label = int(line[-1])

                    if len(float_data) != 65:
                        print(f"Line {data.line_num} skipped: incorrect data length")
                        continue
                    elif not 0 <= current_label < classifications:
                        print(f"Line {data.line_num} skipped: invalid class range")
                        continue
                    elif not all(0 <= num <= 16 for num in float_data[:-1]):
                        print(f"Line {data.line_num} skipped: invalid data range")
                        continue

                    test_data.append(numpy.array(float_data[:-1]).reshape((8,8,1)))
                    test_labels.append(current_label)

                except ValueError:
                    print(f"Line {data.line_num} skipped: incorrect data type")

    except FileNotFoundError:
        print(f"Test data file was not found at {location}")
        return

    test_data = numpy.array(test_data)
    print("\n|Line #|Actual|Model Classification|")
    print("------------------------------------")

    predictions = model.predict(test_data, verbose = 0)
    for line, predict_arr in enumerate(predictions):
        classification = numpy.argmax(predict_arr)
        print(f" {line + 1}\t{test_labels[line]}\t{classification}")
        predicted_labels.append(classification)

    print("------------------------------------")
    predicted_labels = numpy.array(predicted_labels)
    test_labels = numpy.array(test_labels)
    accuracy = (predicted_labels == test_labels).sum()
    print(f"Results: {accuracy} / {len(test_labels)}\n{(accuracy / len(test_labels)):.2%} accuracy\n")

#Create a new model.
def create_model():
    global model
    model = keras.Sequential(name = "digits_model")
    model.add(layers.Input(shape = (8,8,1)))
    model.add(keras.layers.Conv2D(kernel_size = (3, 3), 
                                  activation = 'relu',
                                  filters = 32))
    model.add(keras.layers.MaxPooling2D(pool_size = (2, 2)))
    model.add(keras.layers.Flatten())
    model.add(layers.Dense(32, activation = 'relu'))
    model.add(layers.Dropout(0.2))
    model.add(Dense(classifications, activation = 'softmax'))
    model.compile(optimizer = 'adam', 
                  loss = 'sparse_categorical_crossentropy', 
                  metrics = ['acc'])

#Get training data and train a new model.
def train_model():
    training_size = 0
    print("Enter the location of the training data file.")
    location = input(prompt)
    try:
        with open(location, 'r') as file:
            print("Training data found.")

            training_data = []
            training_labels = []
            data = csv.reader(file)
            for line in data:
                try:
                    float_data = [float(x) for x in line]

                    if len(float_data) != 65:
                        print(f"Line {data.line_num} skipped: incorrect data length")
                        continue
                    elif not 0 <= int(line[-1]) < classifications:
                        print(f"Line {data.line_num} skipped: invalid class range")
                        continue
                    elif not all(0 <= num <= 16 for num in float_data[:-1]):
                        print(f"Line {data.line_num} skipped: invalid data range")
                        continue

                    training_data.append(numpy.array(float_data[:-1]).reshape((8,8,1)))
                    training_labels.append(int(line[-1]))
                except ValueError:
                    print(f"Line {data.line_num} skipped: incorrect data type")
            training_size = len(training_labels)
            print(training_size, " lines of training data read.")

    except FileNotFoundError:
        print(f"Training data file was not found at {location}")
        return False
    
    create_model()
    print("Training model...")
    validation_amount = round(len(training_labels) * .15)
    validation_data = numpy.array(training_data[-validation_amount:])
    validation_labels = numpy.array(training_labels[-validation_amount:])
    training_data = numpy.array(training_data[:-validation_amount])
    training_labels = numpy.array(training_labels[:-validation_amount])
    fit_data = model.fit(
        training_data, training_labels,
        batch_size = round(numpy.sqrt(training_size)),
        epochs = 13,
        validation_data = (validation_data, validation_labels),
        verbose = 0
    )

    #print(fit_data.history)
    evaluation = model.evaluate(training_data, training_labels, verbose = 0)
    print(f"\nTraining results: {evaluation[1]:.2%} accuracy\n")

    #model.summary()
    print("Training complete. Model will be saved to the current directory as: digits_model.keras\n")
    model.save("digits_model.keras")
    return True

###
print("- Can I Get Your Digits? -")
while keep_running:
    print("\nWould you like to train the model? [Y/N]")
    train = input(prompt)

    if train.lower() == 'y':
        if (train_model()):
            run_model()
    elif train.lower() == 'n':
        print("Enter the location of the model file.")
        location = input(prompt)
        try:
            model = keras.models.load_model(location)
            print("Model loaded.\n")
            run_model()
        except FileNotFoundError:
            print(f"Model was not found at {location}")
        except:
            print(f"Error loading model at {location}")

    quit = ''
    while quit.lower() != 'y' and quit.lower() != 'n':
        print("Would you like to quit? [Y/N]")
        quit = input(prompt)
        if quit.lower() == 'y':
            keep_running = False