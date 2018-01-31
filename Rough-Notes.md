**Rough Notes**

**Parallelization**
* Easiest way to do parallelization is probably with the the [DataParallel](http://pytorch.org/docs/master/_modules/torch/nn/parallel/data_parallel.html#DataParallel) and [DistributedDataParallel](http://pytorch.org/docs/master/_modules/torch/nn/parallel/distributed.html#DistributedDataParallel) modules, but this would require a rewrite of the code, since these modules chunk Variables along a designated dimension, but simply shallow copy objects.
*  The rewrite would involve changing the forward methods of the RNNs so that instead of accepting a SupervisedTranslationBatch object, they accept two sequence variables, two length variables, and a permutation variable.
* Then, when running on N gpus, we could pass to the DataParallel Module 5 variables: 
* * Two sequence variables, each consisting of N sequences batches, stacked.  
   * two length variables, each consisting of N original length variables, stacked
   * a permutation variable, consisting of N permutations, stacked
* The DataParallel Module would then proceed to chunk these variables, distributing an appropriate batch to each of the N gpus. 

* An alternative approach would be to use the torch.distributed package to write our own code, so that we can directly distribute batch objects.  This would be cleaner, but might be more work.

* Another possibility: write a wrapper that takes input in Variable input form and passes it to the wrapped module in SupervisedTranslationBatch form.  This would confine all the mess to one place.