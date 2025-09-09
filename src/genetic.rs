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
    fn remainder(&self, input: &Self::Input) -> f32;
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
        s.pool.push(s.new_entry(adam));
        s.peak_remainder = s.pool[0].remainder;
        s
    }

    fn new_entry(&self, val: T) -> PoolEntry<T> {
        let remainder = val.remainder(&self.input);
        PoolEntry {
            entry: val,
            remainder,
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
        let mut last_pool: Vec<PoolEntry<T>> = vec![];
        std::mem::swap(&mut self.pool, &mut last_pool);
        last_pool.sort_by_key(|a| {
            if a.remainder.is_nan() {
                100000
            } else {
                (a.remainder * 99999.0) as i32
            }
        });
        let random_index = || {
            let r = random_range(0..last_pool.len());
            r >> random_range(0..4)
        };

        println!(" -- New Generation -- ");
        println!(
            "median remainder  {}",
            last_pool[last_pool.len() / 2].remainder
        );
        println!("best remainder    {}", last_pool[0].remainder);
        println!("mutating and calc'ing remainders...");

        let mut min_rem = f32::MAX;
        self.pool = (0..self.max_pool)
            .map(|_| {
                let i = random_index();
                let mutated = if last_pool.len() > 1 && random_bool(0.5) {
                    let j = random_index();
                    let (bred, remainder) = self.breed(&last_pool[i], &last_pool[j]);
                    bred.mutate(remainder)
                } else {
                    let remainder = last_pool[i].remainder;
                    last_pool[i].entry.mutate(remainder)
                };
                let entry = self.new_entry(mutated);
                min_rem = entry.remainder.min(min_rem);
                entry
            })
            .collect();

        println!("best remainder: {}", min_rem);
        min_rem
    }

    // returns minimum rem. of both inputs.
    fn breed(&self, a: &PoolEntry<T>, b: &PoolEntry<T>) -> (T, f32) {
        let cross_factor = random::<f32>() / 2.0 + 0.25;
        let bred = a.entry.breed(&b.entry, cross_factor);
        return (bred, a.remainder.min(b.remainder));
    }

    fn best(self) -> T {
        self.pool
            .into_iter()
            .reduce(|acc, x| if acc.remainder < x.remainder { acc } else { x })
            .unwrap()
            .entry
    }
}
