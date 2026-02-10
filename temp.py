def total_evaluation():
    global args
    args = args
    models = next(os.walk(models_dir))[2]
    print(f"Beginning eval of {len(models)} models!")
    data_header = "Model Name, bpp, ratio, MAE, MSE, PSNR, MACs, recon loss, latent loss, perplexity, cluster use, # dec_params, # params\n"
    eval_data = [data_header]
    
    for saved_model in models:
        model_name = saved_model.split(".")[0]
        if model_name.find("lowrank_CELEBA_50ep_0p0003LR_120batch_256hid_4096emb_16dim_2iter_4rank_Truesmooth_8dec") == -1:
            continue
        args = argsparser.load_args(model_name, model_args_dir, args, False)
        ########################################
        ##### Some Parameters
        ########################################
        dataset = args.dataset  # CIFAR10 or MNIST
        args.im_size = 32 if dataset in ["CIFAR10", "MNIST"] else 64  # 64 = celebA 64x64 crop
        train_loader, val_loader, test_loader = get_loaders(dataset, args.batch_size, args.workers, worker_init_fn)

        ########################################
        ##### Declare VQVAE
        ########################################
        criterion = Normal.nll 
        model = {"deepmind": VQVAE,
                 "lowrank": VQVAE_LowRank,
                 "lowrank-convenc": VQVAE_LowRank_ConvEnc}[args.model]

        input_channels = 1 if dataset=="MNIST" else 3
        vae_model = model(args=args, input_channels=input_channels)
        optimizer = torch.optim.Adam(vae_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        
        ########################################
        ##### Load pretrained VQVAE?
        ########################################
        load_path = os.path.join(models_dir, saved_model)
        if os.path.isfile(load_path):
            print(f"=> loading checkpoint '{load_path}'...", end=" ")
            checkpoint = torch.load(load_path, weights_only=False)
            last_epoch = checkpoint['epoch']
            if (len(args.gpus) > 1):
                if torch.cuda.device_count() > 1:
                    vae_model = nn.DataParallel(vae_model)
            vae_model.to("cuda")
            vae_model.load_state_dict(checkpoint['state_dict'])
            # if (saved_model.find("512batch") == -1):
            #     vae_model.to("cuda")            
        
            num_params = param_count(vae_model, _print=False)
            dec_params = param_count(vae_model, _print=False, name_filter="smooth_conv" if model_name.find("lowrank_") > -1 else "decoder")
            _, info = validation_step(val_loader if test_loader is None else test_loader, vae_model, criterion, optimizer, last_epoch, False)
            MAE, MSE, PSNR = sample_MAE_MSE_PSNR(val_loader if test_loader is None else test_loader, vae_model, False)
            bpp, ratio = eval_compression(args, _print=False)
            macs = calc_MACs(model_name, args)
            recon = info["recon_loss"]
            latent = info["latent_loss"]
            perp = info["perplexity"]
            clust = info["cluster_use"]
            data_str = f"{model_name}, {bpp}, {ratio}, {MAE}, {MSE}, {PSNR}, {macs}, {recon}, {latent}, {perp}, {clust}, {dec_params}, {num_params}\n"
            eval_data.append(data_str)
            print("Done!")
        else:
            print(f"=> no checkpoint found at '{load_path}', breaking eval...")
            exit()
    with open("./evalX.csv", 'w') as f:
        for data_line in eval_data:
            f.write(data_line)
    print("Eval finished!")