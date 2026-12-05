from email import parser
import os, sys, csv, time, yaml, random, logging, argparse, traceback
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler

sys.path.insert(0,os.getcwd())
from datasets.sampler import GOT10kPairDataset
from models.oammt import OAMMT
from libs.utils.losses import a0_tracking_loss


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_logger(logdir):
    os.makedirs(logdir,exist_ok=True)
    logger=logging.getLogger("OAMMT")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt=logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh=logging.FileHandler(os.path.join(logdir,"train.log"))
    sh=logging.StreamHandler(sys.stdout)
    fh.setFormatter(fmt); sh.setFormatter(fmt)
    logger.addHandler(fh); logger.addHandler(sh)
    return logger


def save_error(logdir,logger,epoch,batch,stage):
    msg=f"\nFAILED | epoch={epoch} batch={batch} stage={stage}\n"
    msg+=traceback.format_exc()
    with open(os.path.join(logdir,"errors.log"),"a") as f:
        f.write(msg+"\n")
    logger.error(msg)


def build_dataset(cfg,split):
    d=cfg["DATA"]
    training=split=="train"
    return GOT10kPairDataset(
        root=d["ROOT"],split=split,
        template_size=d["TEMPLATE"]["SIZE"],
        search_size=d["SEARCH"]["SIZE"],
        samples_per_epoch=d["TRAIN"]["SAMPLE_PER_EPOCH"] if training
                         else d["VAL"]["SAMPLE_PER_EPOCH"],
        cfg=cfg)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",default="configs/oammt_got10k.yaml")
    parser.add_argument("--resume",default=None)
    args=parser.parse_args()

    with open(args.config) as f: cfg=yaml.safe_load(f)
    out=cfg["OUTPUT"]["CHECKPOINT_DIR"]
    logdir=cfg["OUTPUT"]["LOG_DIR"]
    os.makedirs(out,exist_ok=True); os.makedirs(logdir,exist_ok=True)
    logger=make_logger(logdir)
    seed_all(cfg["RUNTIME"]["SEED"])

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    gpu_ids=cfg["RUNTIME"]["GPU_IDS"]
    available=torch.cuda.device_count()
    if len(gpu_ids)>available:
        raise RuntimeError(f"Requested GPUs {gpu_ids}, but only {available} visible")
    torch.cuda.set_device(gpu_ids[0])
    device=torch.device(f"cuda:{gpu_ids[0]}")
    torch.backends.cudnn.enabled = False
    print("cuDNN enabled:", torch.backends.cudnn.enabled, flush=True)

    train_cfg=cfg["TRAIN"]
    data_cfg=cfg["DATA"]
    n_gpu=len(gpu_ids)
    per_gpu=train_cfg["BATCH_SIZE_PER_GPU"]
    global_batch=per_gpu*n_gpu
    accum=train_cfg["ACCUM_ITER"]
    epochs=train_cfg["EPOCH"]
    search_n=data_cfg["SEARCH"]["NUMBER"]
    frame_stride=data_cfg["SEARCH"]["FRAME_STRIDE"]

    logger.info("="*65)
    logger.info("OAMMT A0 TRAINING")
    logger.info("Backbone: HiViT-Small | Random initialization")
    logger.info("Parameters: trainable from scratch")
    logger.info("GPUs: %s | per-GPU batch: %d | global batch: %d",
                gpu_ids,per_gpu,global_batch)
    logger.info("Search images/template: %d",search_n)
    logger.info("Accumulation: %d | effective batch: %d",
                accum,global_batch*accum)
    logger.info("Epochs: %d | samples/epoch: %d",epochs,
                data_cfg["TRAIN"]["SAMPLE_PER_EPOCH"])
    logger.info("AMP: %s | gradient clip: %s",
                train_cfg["AMP"],train_cfg["GRAD_CLIP_NORM"])
    logger.info("="*65)

    stage="DATASET"
    try:
        train_ds=build_dataset(cfg,"train")
        val_ds=build_dataset(cfg,"val")
        train_loader=DataLoader(
            train_ds,batch_size=global_batch,shuffle=True,
            num_workers=train_cfg["NUM_WORKER"],pin_memory=True,
            drop_last=True,persistent_workers=train_cfg["NUM_WORKER"]>0)
        val_loader=DataLoader(
            val_ds,batch_size=global_batch,shuffle=False,
            num_workers=train_cfg["NUM_WORKER"],pin_memory=True,
            drop_last=False,persistent_workers=train_cfg["NUM_WORKER"]>0)
        logger.info("Train batches: %d | validation batches: %d",
                    len(train_loader),len(val_loader))

        stage="MODEL"
        model=OAMMT(cfg).to(device)
        model=nn.DataParallel(model,device_ids=gpu_ids,
                              output_device=gpu_ids[0])
        logger.info("Model parameters: %.3f M",
                    sum(p.numel() for p in model.parameters())/1e6)

        base_lr=train_cfg["LR"]
        backbone_lr=base_lr*train_cfg["BACKBONE_MULTIPLIER"]
        optimizer=torch.optim.AdamW([
            {"params":model.module.backbone.parameters(),"lr":backbone_lr},
            {"params":model.module.head.parameters(),"lr":base_lr}
        ],weight_decay=train_cfg["WEIGHT_DECAY"])

        amp_enabled=bool(train_cfg["AMP"])
        scaler=GradScaler("cuda",enabled=amp_enabled,init_scale=1024.0)
        loss_cfg=train_cfg["LOSS"]
        start_epoch=1
        best_val=float("inf")

        if args.resume:
            ckpt=torch.load(args.resume,map_location="cpu",weights_only=False)
            model.module.load_state_dict(ckpt["model"],strict=True)
            optimizer.load_state_dict(ckpt["optimizer"])
            if ckpt.get("scaler"):
                scaler.load_state_dict(ckpt["scaler"])
            start_epoch=int(ckpt["epoch"])+1
            best_val=float(ckpt.get("val_loss",float("inf")))
            logger.info("Resumed from %s | starting epoch %d | best val %.5f",
                        args.resume,start_epoch,best_val)
        csv_path=os.path.join(logdir,"metrics.csv")
        if not (args.resume and os.path.exists(csv_path)):
            with open(csv_path,"w",newline="") as f:
                csv.writer(f).writerow([
                    "epoch","train_loss","focal","siou","l1","train_iou",
                    "val_loss","val_iou","epoch_seconds","peak_gpu_gb"])

        for epoch in range(start_epoch,epochs+1):
            # Linear warmup followed by one step LR drop.
            warm=train_cfg["WARMUP"]
            warm_factor=min(1.0,epoch/max(1,warm["EPOCHS"])) if warm["ENABLED"] else 1.0
            drop_factor=(train_cfg["SCHEDULER"]["DECAY_RATE"]
                         if epoch>=train_cfg["SCHEDULER"]["LR_DROP_EPOCH"] else 1.0)
            for group,base in zip(optimizer.param_groups,[backbone_lr,base_lr]):
                group["lr"]=base*warm_factor*drop_factor

            model.train()
            sums={"loss":0.,"focal":0.,"siou":0.,"l1":0.,"iou":0.}
            start_epoch=time.time()
            optimizer.zero_grad(set_to_none=True)
            logger.info("========== EPOCH %03d/%03d | LR backbone %.7g head %.7g ==========",
                        epoch,epochs,optimizer.param_groups[0]["lr"],
                        optimizer.param_groups[1]["lr"])

            for step,batch in enumerate(train_loader,1):
                stage="DATA_TO_GPU"
                t0=time.time()
                try:
                    template=batch["template"].to(device,non_blocking=True)
                    search=batch["search"].to(device,non_blocking=True)
                    gt=batch["search_box"].to(device,non_blocking=True)
                    data_time=time.time()-t0

                    if search.ndim!=5 or search.shape[1]!=search_n:
                        raise RuntimeError(
                            f"Expected search [B,{search_n},3,H,W], got {tuple(search.shape)}")
                    if gt.shape[1]!=search_n:
                        raise RuntimeError(
                            f"Expected {search_n} search boxes, got {tuple(gt.shape)}")

                    stage="FORWARD"
                    t1=time.time()
                    with autocast("cuda",enabled=amp_enabled):
                        pred=model(template,search)
                        # DataParallel gathers non-tensor dictionary values;
                        # restore the scalar stride on the main process.
                        pred["stride"]=cfg["MODEL"]["BACKBONE"]["PATCH_SIZE"]
                        stage="LOSS"
                        loss,metrics=a0_tracking_loss(
                            pred,gt,
                            lambda_focal=loss_cfg["CLASSIFICATION_WEIGHT"],
                            lambda_siou=loss_cfg["SIOU_WEIGHT"],
                            lambda_l1=loss_cfg["L1_WEIGHT"])
                    forward_loss_time=time.time()-t1

                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss: {loss.item()}")

                    group_size=min(accum,len(train_loader)-
                                   ((step-1)//accum)*accum)
                    stage="BACKWARD"
                    scaler.scale(loss/group_size).backward()

                    optimizer_step=(step%accum==0 or step==len(train_loader))
                    grad_norm=0.
                    if optimizer_step:
                        scaler.unscale_(optimizer)
                        params=[p for p in model.parameters() if p.grad is not None]
                        finite=all(torch.isfinite(p.grad).all().item() for p in params)

                        if finite:
                            grad_norm=nn.utils.clip_grad_norm_(params,train_cfg["GRAD_CLIP_NORM"])
                            scaler.step(optimizer)
                        else:
                            grad_norm=float("inf")
                            logger.warning("Non-finite gradients | epoch=%d batch=%d",epoch,step)

                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)

                    sums["loss"]+=loss.item()
                    sums["focal"]+=metrics["focal_loss"].item()
                    sums["siou"]+=metrics["siou_loss"].item()
                    sums["l1"]+=metrics["l1_loss"].item()
                    sums["iou"]+=metrics["iou"].item()

                    if step%train_cfg["PRINT_INTERVAL"]==0 or step==1:
                        mem=max(torch.cuda.memory_allocated(g)/1024**3
                                for g in gpu_ids)
                        logger.info(
                            "E%03d B%05d/%05d | loss %.4f focal %.4f "
                            "siou %.4f l1 %.4f IoU %.4f | data %.3fs "
                            "forward+loss %.3fs | grad %.4f | maxGPU %.2fGB",
                            epoch,step,len(train_loader),loss.item(),
                            metrics["focal_loss"].item(),
                            metrics["siou_loss"].item(),
                            metrics["l1_loss"].item(),metrics["iou"].item(),
                            data_time,forward_loss_time,float(grad_norm),mem)
                        if step==1:
                            logger.info("Input template %s | search %s | GT %s",
                                tuple(template.shape),tuple(search.shape),
                                tuple(gt.shape))
                            logger.info("Prediction heatmap %s | boxes %s",
                                tuple(pred["heatmap_logits"].shape),
                                tuple(pred["bbox_distances"].shape))
                except Exception:
                    save_error(logdir,logger,epoch,step,stage)
                    raise

            n=max(1,len(train_loader))
            train_avg={k:v/n for k,v in sums.items()}
            epoch_time=time.time()-start_epoch
            logger.info("TRAIN EPOCH %03d | loss %.5f focal %.5f SIoU %.5f "
                        "L1 %.5f IoU %.5f | %.1f sec",
                        epoch,train_avg["loss"],train_avg["focal"],
                        train_avg["siou"],train_avg["l1"],
                        train_avg["iou"],epoch_time)

            val_loss=val_iou=float("nan")
            if epoch%train_cfg["VAL_EPOCH_INTERVAL"]==0 or epoch==1:
                stage="VALIDATION"
                model.eval()
                vs=vi=0.
                with torch.no_grad():
                    for vb in val_loader:
                        vt=vb["template"].to(device,non_blocking=True)
                        vx=vb["search"].to(device,non_blocking=True)
                        vg=vb["search_box"].to(device,non_blocking=True)
                        with autocast("cuda",enabled=amp_enabled):
                            vp=model(vt,vx)
                            vp["stride"]=cfg["MODEL"]["BACKBONE"]["PATCH_SIZE"]
                            vl,vm=a0_tracking_loss(
                                vp,vg,
                                lambda_focal=loss_cfg["CLASSIFICATION_WEIGHT"],
                                lambda_siou=loss_cfg["SIOU_WEIGHT"],
                                lambda_l1=loss_cfg["L1_WEIGHT"])
                        if not torch.isfinite(vl):
                            raise FloatingPointError("Non-finite validation loss")
                        vs+=vl.item(); vi+=vm["iou"].item()
                val_loss=vs/max(1,len(val_loader))
                val_iou=vi/max(1,len(val_loader))
                logger.info("VALIDATION EPOCH %03d | loss %.5f | IoU %.5f",
                            epoch,val_loss,val_iou)

            with open(csv_path,"a",newline="") as f:
                csv.writer(f).writerow([
                    epoch,train_avg["loss"],train_avg["focal"],
                    train_avg["siou"],train_avg["l1"],train_avg["iou"],
                    val_loss,val_iou,epoch_time,
                    max(torch.cuda.max_memory_allocated(g)/1024**3
                        for g in gpu_ids)])

            state={"epoch":epoch,"model":model.module.state_dict(),
                   "optimizer":optimizer.state_dict(),"scaler":scaler.state_dict(),
                   "config":cfg,"train":train_avg,
                   "val_loss":val_loss,"val_iou":val_iou}
            if epoch%train_cfg["SAVE_INTERVAL"]==0:
                path=os.path.join(out,f"oammt_a0_epoch_{epoch:03d}.pth")
                torch.save(state,path)
                logger.info("Saved checkpoint: %s",path)
            if np.isfinite(val_loss) and val_loss<best_val:
                best_val=val_loss
                torch.save(state,os.path.join(out,"best.pth"))
                logger.info("Saved best checkpoint; validation loss %.5f",best_val)

        torch.save({"epoch":epochs,"model":model.module.state_dict(),
                    "optimizer":optimizer.state_dict(),"config":cfg},
                   os.path.join(out,"last.pth"))
        logger.info("TRAINING COMPLETED")

    except Exception:
        save_error(logdir,logger,"UNKNOWN","UNKNOWN",stage)
        raise


if __name__=="__main__":
    main()
