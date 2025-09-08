use rand::{random, random_bool, random_range};

// An evolve-avable piece of the genetic algorithm.
pub trait Evolver {
    type Input;

    // Weight is how much of self/other to blend. 0.0 = self, 1.0 = other.
    fn breed(&self, other: &Self, weight: f32) -> Self;
    // Mutation rate is a number 0 through 1.
    // The mutation rate is scaled back with the average error rate.
    fn mutate(&self, rate: f32) -> Self;
    // After a certain number of gens, we can add parameters
    fn grow(&self) -> Self;
    // Aka "Error".
    // Returns an f64 if there can be an error function.
    // Or a nil if the judge hit some rejection criteria.
    fn remainder(&self, input: &Self::Input) -> Result<f32, ()>;
}

pub fn evolve<T: Evolver>(
    adam: T,
    max_pool: usize,
    generations: usize,
    grow_interval: usize,
    input: T::Input,
) -> T {
    let mut ga = GeneticAlgorithm::new(adam, max_pool, input);
    for i in 0..generations {
        if i > 1 && i % grow_interval == 0 {
            ga.grow();
        }
        ga.generation();
    }
    ga.best()
}

struct PoolEntry<T: Evolver> {
    entry: T,
    remainder: f32,
}

struct GeneticAlgorithm<T: Evolver> {
    pool: Vec<PoolEntry<T>>,
    max_pool: usize,
    input: T::Input,
    peak_remainder: f32,
}

impl<T: Evolver> GeneticAlgorithm<T> {
    fn new(adam: T, max_pool: usize, input: T::Input) -> Self {
        let mut s = Self {
            pool: vec![],
            max_pool,
            input,
            peak_remainder: 0.0,
        };
        s.pool.push(
            s.new_entry(adam)
                .expect("Default value must pass rejection criteria."),
        );
        s.peak_remainder = s.pool[0].remainder;
        s
    }

    fn new_entry(&self, val: T) -> Result<PoolEntry<T>, ()> {
        match val.remainder(&self.input) {
            Ok(remainder) => Ok(PoolEntry {
                entry: val,
                remainder,
            }),
            // Err(err) => Err(err),
            Err(_) => Ok(PoolEntry {
                entry: val,
                remainder: 500.0,
            }),
        }
    }

    fn grow(&mut self) {
        println!("growing");
        self.pool = self
            .pool
            .iter()
            .map(|p| PoolEntry {
                entry: p.entry.grow(),
                remainder: p.remainder,
            })
            .collect();
    }

    fn generation(&mut self) -> f32 {
        let (total_rem, min_rem) = self.pool.iter().fold((0.0_f32, f32::MAX), |(sum, min), p| {
            (sum + p.remainder, min.min(p.remainder))
        });
        let last_avg = total_rem / self.pool.len() as f32;
        let top_quarter = min_rem * 1.5;

        // clear out the existing pool, filter down to top entries
        let mut last_pool: Vec<PoolEntry<T>> = vec![];
        std::mem::swap(&mut self.pool, &mut last_pool);
        let top_pool: Vec<_> = last_pool
            .into_iter()
            .filter(|p| p.remainder <= top_quarter)
            .collect();
        let rep_count = self.max_pool / top_pool.len();

        println!(" -- New Generation -- ");
        println!("average remainder {}", last_avg,);
        println!("best remainder    {}", min_rem,);
        println!("top pool          {}", top_pool.len());
        println!("mutating and calc'ing remainders...");

        let mut min_rem = f32::MAX;
        for i in 0..top_pool.len() {
            let mut j = 0;
            while j < rep_count {
                let mutated = if top_pool.len() > 1 && random_bool(0.1) {
                    let (bred, remainder) = self.breed(&top_pool, i);
                    bred.mutate(remainder)
                } else {
                    let remainder = top_pool[i].remainder;
                    top_pool[i].entry.mutate(remainder)
                };
                match self.new_entry(mutated) {
                    Ok(result) => {
                        min_rem = result.remainder.min(min_rem);
                        j += 1;
                        self.pool.push(result);
                    }
                    Err(_) => {}
                }
            }
        }

        println!("best remainder: {}", min_rem);
        min_rem
    }

    // returns minimum rem. of both inputs.
    fn breed(&self, top_pool: &Vec<PoolEntry<T>>, i: usize) -> (T, f32) {
        let rand_i = (i + random_range(0..top_pool.len() - 1)) % top_pool.len();
        let cross_factor = random::<f32>() / 2.0 + 0.25;
        let bred = top_pool[i]
            .entry
            .breed(&top_pool[rand_i].entry, cross_factor);
        return (bred, top_pool[i].remainder.min(top_pool[rand_i].remainder));
    }

    fn best(self) -> T {
        self.pool
            .into_iter()
            .reduce(|acc, x| if acc.remainder < x.remainder { acc } else { x })
            .unwrap()
            .entry
    }
}
