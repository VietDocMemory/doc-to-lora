def wandb_enabled(rank, report_to):
    return rank == 0 and "wandb" in (report_to or [])
