system('caffeinate -idm &');
run_permcp('/Users/andrewperun/Senior Thesis/Code/data2/allT_units_2-23', 'shift', 2, 15, 5, 12);
% run_permcp('/Users/andrewperun/Senior Thesis/Code/data/11-20/sigT_units_11-20', 'shift', 26, 30, 5, 12);
system('killall caffeinate');
