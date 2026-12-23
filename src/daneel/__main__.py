import argparse
from datetime import datetime, timezone

from daneel.parameters import Parameters


def main():
    parser = argparse.ArgumentParser(description="Model and analyse exoplanet transits.")

    parser.add_argument(
        "-i",
        "--input",
        dest="input_file",
        type=str,
        required=True,
        help="Input par file to pass",
    )

    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("-t", "--transit", action="store_true", help="Plot a transit light curve")
    actions.add_argument("-d", "--detect", "--detection", action="store_true", help="Run exoplanet detection")
    actions.add_argument("-a", "--atmosphere", action="store_true", help="Run atmospheric characterisation")
    actions.add_argument("--dream", action="store_true", help="Train a GAN and generate synthetic transit light curves")
    parser.add_argument("-o", "--output", default="lc.png", help="Output image for --transit")

    parser.add_argument("-m", "--model", default=None, help="Classification Model for --detect")
    parser.add_argument("-dm", "-detection_mode", default="train", help="Detection modality for --detect: train or evaluate")
    parser.add_argument("-of", "--output_folder", default="model")
    parser.add_argument("-am", "--atmosphere_mode", default="model", help="Modality for atmospheric modeling (options: model, retrieve")

    args = parser.parse_args()

    """Launch Daneel"""
    start = datetime.now(timezone.utc)

    input_pars = Parameters(args.input_file).params
    supported_models = ['dt', 'rf', 'cnn'] # Implemented models to choose from
    # Each action imports only what it needs: daneel.detection loads TensorFlow,
    # which must not be loaded together with PyTorch (used by --dream).
    if args.transit:
        from daneel.detection import Transit

        transit = Transit(input_pars['transit'])
        transit.plot_light_curve(args.output)
    elif args.detect:
        from daneel.detection import RFClassifier, CNNClassifier, DTClassifier

        # In case no model given in the daneel command, look for it in the input file
        if args.model == None:
            if input_pars['classifier']['type'] in supported_models:
                args.model = input_pars['classifier']['type']
            else: # If everything fails, default to random forest model
                args.model = 'rf'
                print('No model choice found, defaulting to RF model...')
        if args.model == 'cnn':     # CNN
            detect = CNNClassifier(input_pars['classifier'])
            if args.dm == "train":
                detect.run()
                detect.save_model(args.output_folder)
                if detect.make_plots:
                    detect.plot_all(args.output_folder)
            elif args.dm == "evaluate":
                detect.load_trained_model()
                detect.evaluate_model()
        elif args.model == 'rf':    # Random Forest
            detect = RFClassifier(input_pars['classifier'])
            if args.dm == "train":
                detect.run()
                detect.save_model(args.output_folder)
                if detect.make_plots:
                    detect.make_statistic_plots(args.output_folder)
            elif args.dm == "evaluate":
                detect.load_trained_model()
                detect.evaluate_model()
        elif args.model == 'dt':    # Decision Tree
            detect = DTClassifier(input_pars['classifier'])
            if args.dm == "train":
                detect.run()
                detect.save_model(args.output_folder)
                if detect.make_plots:
                    detect.make_statistic_plots(args.output_folder)
            elif args.dm == "evaluate":
                detect.load_trained_model()
                detect.evaluate_model()
        else:
            print('Unknown or unimplemented model')
    elif args.atmosphere:
        if args.atmosphere_mode == "model":
            from daneel.atmosphere import ForwardModel
            atm = ForwardModel(input_pars['atmosphere'])
            atm.build_model()
            atm.output_model()
        elif args.atmosphere_mode == "retrieve":
            from daneel.atmosphere import ForwardModel, Retriever
            mod = ForwardModel(input_pars['atmosphere'])
            mod.run()
            retriever = Retriever(input_pars['atmosphere'])
            retriever.load_model(mod)
            retriever.optimize()
        elif args.atmosphere_mode == "plot": # Secret option to plot data with forward model
            from daneel.atmosphere import ForwardModel, Retriever
            mod = ForwardModel(input_pars['atmosphere'])
            mod.run()
            retriever = Retriever(input_pars['atmosphere'])
            retriever.load_model(mod)
            retriever.plot_data()
        else:
            print('I do not know what you want me to do.')

        #parser.error("atmospheric characterisation is not implemented yet; use --transit")
    elif args.dream:
        if "dream" not in input_pars:
            parser.error("--dream needs a 'dream' section in the YAML file (see examples/dream.yaml)")
        # imported here so torch is only needed for --dream
        from daneel.dream import dream
        dream(input_pars["dream"])

    finish = datetime.now(timezone.utc)
    print(f"Daneel completed in {(finish - start).total_seconds():.2f}s")
    # print('Current time: ' + str(finish)) # For debugging, to make sure editing correct file

if __name__ == "__main__":
    main()
