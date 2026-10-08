import acl
import sys
acl.init(); acl.rt.set_device(0)
mid, ret = acl.mdl.load_from_file(sys.argv[1]); print('load', mid, ret)
d = acl.mdl.create_desc(); print('desc', acl.mdl.get_desc(d, mid))
print('inputs', acl.mdl.get_num_inputs(d), acl.mdl.get_input_size_by_index(d, 0), acl.mdl.get_input_dims(d, 0))
print('outputs', acl.mdl.get_num_outputs(d))
for i in range(acl.mdl.get_num_outputs(d)):
    print(i, acl.mdl.get_output_size_by_index(d, i), acl.mdl.get_output_dims(d, i), acl.mdl.get_output_data_type(d, i))
